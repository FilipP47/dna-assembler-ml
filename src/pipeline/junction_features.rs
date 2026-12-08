//! Per-junction features shared by the training-data generator and by the
//! branch resolvers that run during traversal.
//!
//! Keeping one implementation means a model sees the same inputs at
//! inference time as the rows it was trained on:
//!   - `covered_branches` - outgoing branches that pass the coverage filter,
//!     with their sequences
//!   - `extract_branch_sequence` - the first bases along one branch
//!   - `CoverageSummary` - `total_reads` and `cov_ratio_max` over those branches
//!   - `upstream_repeat_len` - shared-repeat length before the junction

use std::collections::HashSet;

use crate::core::graph::{DeBruijnGraph, DeBruijnNode};
use crate::core::kmer::{KmerKey, NodeId, INDEX_TO_BASE};

/// Upper bound on the backward walk of `upstream_repeat_len`, so pathological
/// paths terminate.
pub const REPEAT_LEN_CAP: usize = 300;

/// One outgoing branch of a branching node that passed the coverage filter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Branch {
    /// Index of the branch's first base (0-3 for A/C/G/T); also its slot in
    /// `DeBruijnNode::out_edges`.
    pub base_idx: usize,
    /// First bases of the branch, see `extract_branch_sequence`.
    pub sequence: String,
    /// Coverage of the branch's first edge.
    pub coverage: u32,
}

/// Outgoing branches of a branching node after the coverage filter.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CoveredBranches {
    /// Branches with coverage >= the threshold, in base order (A, C, G, T).
    pub branches: Vec<Branch>,
    /// Number of existing branches dropped for coverage below the threshold.
    pub skipped_low_cov: usize,
}

/// Collect the outgoing branches of `node` whose first edge has coverage
/// `>= min_branch_coverage`, each with up to `branch_len` bases of sequence.
///
/// Empty slots and edges missing from the graph are ignored and not counted
/// as skipped.
pub fn covered_branches(
    graph: &DeBruijnGraph,
    node: &DeBruijnNode,
    min_branch_coverage: u32,
    branch_len: usize,
) -> CoveredBranches {
    let mut out = CoveredBranches::default();
    for (base_idx, slot) in node.out_edges.iter().enumerate() {
        let Some(edge_key) = slot else { continue };
        let Some(edge) = graph.edges.get(edge_key) else {
            continue;
        };
        if edge.coverage < min_branch_coverage {
            out.skipped_low_cov += 1;
            continue;
        }
        out.branches.push(Branch {
            base_idx,
            sequence: extract_branch_sequence(graph, edge_key, branch_len),
            coverage: edge.coverage,
        });
    }
    out
}

/// Walk along `first_edge` for up to `branch_len` steps, collecting the last
/// base of each edge.
///
/// The first base is the branch's own base (the branching node's (k-1)-mer is not
/// included). The walk stops early at a dead end or at the next node with
/// `out_degree != 1`, so the sequence stays unambiguous.
pub fn extract_branch_sequence(
    graph: &DeBruijnGraph,
    first_edge: &KmerKey,
    branch_len: usize,
) -> String {
    let mut seq = String::with_capacity(branch_len);
    let mut current = first_edge.clone();

    while seq.len() < branch_len {
        let Some(edge) = graph.edges.get(&current) else {
            break;
        };
        seq.push(INDEX_TO_BASE[current.last_base_idx()]);

        let Some(next_node) = graph.nodes.get(&edge.to) else {
            break;
        };
        if next_node.out_degree != 1 {
            break;
        }
        current = match next_node.single_out_edge() {
            Some(k) => k.clone(),
            None => break,
        };
    }
    seq
}

/// Aggregate coverage of a junction's covered branches.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoverageSummary {
    /// Sum of the branch coverages.
    pub total_reads: u32,
    /// Highest branch coverage divided by `total_reads`; 0.0 when the total is 0.
    pub cov_ratio_max: f64,
}

impl CoverageSummary {
    /// Summarise the coverages of the branches kept by `covered_branches`.
    pub fn from_branches(branches: &[Branch]) -> Self {
        let total_reads: u32 = branches.iter().map(|b| b.coverage).sum();
        let max_cov = branches.iter().map(|b| b.coverage).max().unwrap_or(0);
        let cov_ratio_max = if total_reads > 0 {
            max_cov as f64 / total_reads as f64
        } else {
            0.0
        };
        Self {
            total_reads,
            cov_ratio_max,
        }
    }
}

/// Length (in backward steps / bases) of the repeat region preceding a junction.
///
/// Walks backward from `node_id` along the unique incoming path, counting
/// steps until it reaches a convergence point (a node with `in_degree >= 2`,
/// where two genomic copies merge into the shared repeat) or a source. That
/// convergence point is where the unique upstream sequences diverge, so the
/// returned count is how many bases of shared repeat sit between the junction
/// and the first position that could distinguish which genomic copy the path
/// came from.
///
/// A visited set guards against cycles, and the walk stops after
/// `REPEAT_LEN_CAP` steps. A value below the context window means the
/// disambiguating sequence is captured (typical of `Known` labels); a value
/// at/above it means the whole context is inside the repeat (typical of
/// `Ambiguous`).
pub fn upstream_repeat_len(graph: &DeBruijnGraph, node_id: &NodeId) -> usize {
    let mut current = node_id.clone();
    let mut visited: HashSet<NodeId> = HashSet::new();
    let mut steps = 0;

    while steps < REPEAT_LEN_CAP {
        if !visited.insert(current.clone()) {
            break; // cycle
        }
        let Some(node) = graph.nodes.get(&current) else {
            break;
        };
        if node.in_degree >= 2 || node.in_degree == 0 {
            break; // convergence point (upstream sequences diverge) or source
        }
        let Some(in_edge) = node.in_edges.iter().flatten().next() else {
            break;
        };
        let Some(edge) = graph.edges.get(in_edge) else {
            break;
        };
        current = edge.from.clone();
        steps += 1;
    }
    steps
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infra::io::DnaRead;
    use rand::{rngs::StdRng, Rng, SeedableRng};

    const K: usize = 21;

    /// Seeded random ACGT string.
    fn random_seq(rng: &mut StdRng, len: usize) -> String {
        (0..len)
            .map(|_| INDEX_TO_BASE[rng.gen_range(0..4)])
            .collect()
    }

    /// Graph where each `(sequence, copies)` adds `copies` to every k-mer's coverage.
    fn graph_from(reads: &[(String, usize)]) -> DeBruijnGraph {
        let reads: Vec<DnaRead> = reads
            .iter()
            .flat_map(|(seq, n)| (0..*n).map(move |_| DnaRead::new("r", seq.clone())))
            .collect();
        DeBruijnGraph::build(&reads, K).unwrap()
    }

    /// Node id of the last (k-1) bases of `seq`.
    fn node_of(seq: &str) -> NodeId {
        NodeId::encode(&seq.as_bytes()[seq.len() - (K - 1)..])
    }

    /// Edge key of the k-mer ending `prefix` and followed by `base`.
    fn edge_after(prefix: &str, base: char) -> KmerKey {
        let kmer = format!("{}{base}", &prefix[prefix.len() - (K - 1)..]);
        KmerKey::encode(kmer.as_bytes())
    }

    #[test]
    fn branch_sequence_is_cut_at_branch_len_and_starts_with_branch_base() {
        let mut rng = StdRng::seed_from_u64(1);
        let prefix = random_seq(&mut rng, 40);
        let tail = format!("G{}", random_seq(&mut rng, 59));
        let graph = graph_from(&[(format!("{prefix}{tail}"), 1)]);

        let seq = extract_branch_sequence(&graph, &edge_after(&prefix, 'G'), 25);

        assert_eq!(seq, tail[..25]);
    }

    #[test]
    fn branch_sequence_stops_at_dead_end() {
        let mut rng = StdRng::seed_from_u64(2);
        let prefix = random_seq(&mut rng, 40);
        let tail = format!("T{}", random_seq(&mut rng, 9));
        let graph = graph_from(&[(format!("{prefix}{tail}"), 1)]);

        let seq = extract_branch_sequence(&graph, &edge_after(&prefix, 'T'), 100);

        assert_eq!(seq, tail);
    }

    #[test]
    fn branch_sequence_stops_after_reaching_next_junction() {
        let mut rng = StdRng::seed_from_u64(3);
        let prefix = random_seq(&mut rng, 40);
        let tail = format!("A{}", random_seq(&mut rng, 59));
        // A second read leaves the tail after 20 bases.
        let fork_base = if tail.as_bytes()[20] == b'C' {
            'G'
        } else {
            'C'
        };
        let fork = format!("{}{fork_base}{}", &tail[..20], random_seq(&mut rng, 30));
        let graph = graph_from(&[
            (format!("{prefix}{tail}"), 1),
            (format!("{prefix}{fork}"), 1),
        ]);

        let seq = extract_branch_sequence(&graph, &edge_after(&prefix, 'A'), 100);

        assert_eq!(seq, tail[..20]);
    }

    #[test]
    fn covered_branches_filters_by_coverage_in_base_order() {
        let mut rng = StdRng::seed_from_u64(4);
        let prefix = random_seq(&mut rng, 40);
        let tails: Vec<String> = ['T', 'A', 'C']
            .iter()
            .map(|b| format!("{b}{}", random_seq(&mut rng, 29)))
            .collect();
        let graph = graph_from(&[
            (format!("{prefix}{}", tails[0]), 3),
            (format!("{prefix}{}", tails[1]), 2),
            (format!("{prefix}{}", tails[2]), 1),
        ]);
        let node = &graph.nodes[&node_of(&prefix)];

        let got = covered_branches(&graph, node, 2, 10);

        assert_eq!(got.skipped_low_cov, 1);
        let summary: Vec<(usize, &str, u32)> = got
            .branches
            .iter()
            .map(|b| (b.base_idx, b.sequence.as_str(), b.coverage))
            .collect();
        assert_eq!(
            summary,
            vec![(0, &tails[1][..10], 2), (3, &tails[0][..10], 3)]
        );
    }

    #[test]
    fn coverage_summary_matches_definition() {
        let branch = |coverage| Branch {
            base_idx: 0,
            sequence: String::new(),
            coverage,
        };

        let s = CoverageSummary::from_branches(&[branch(3), branch(1)]);
        assert_eq!(s.total_reads, 4);
        assert_eq!(s.cov_ratio_max, 0.75);

        let empty = CoverageSummary::from_branches(&[]);
        assert_eq!((empty.total_reads, empty.cov_ratio_max), (0, 0.0));
    }

    #[test]
    fn repeat_len_counts_steps_back_to_merge_point() {
        // Two unique upstream sequences merge into a 30 bp repeat, which then
        // branches again.
        let mut rng = StdRng::seed_from_u64(5);
        let repeat = random_seq(&mut rng, 30);
        // The upstream sequences end in different bases, so they merge exactly
        // at the repeat.
        let (f1, f2) = (
            format!("{}A", random_seq(&mut rng, 39)),
            format!("{}C", random_seq(&mut rng, 39)),
        );
        let (t1, t2) = (
            format!("A{}", random_seq(&mut rng, 29)),
            format!("C{}", random_seq(&mut rng, 29)),
        );
        let graph = graph_from(&[
            (format!("{f1}{repeat}{t1}"), 1),
            (format!("{f2}{repeat}{t2}"), 1),
        ]);
        let split = node_of(&format!("{f1}{repeat}"));
        let merge = node_of(&format!("{f1}{}", &repeat[..K - 1]));
        assert_eq!(graph.nodes[&merge].in_degree, 2);

        // The convergence point holds the first k-1 repeat bases; each
        // remaining repeat base is one step back from the branching node.
        assert_eq!(upstream_repeat_len(&graph, &split), 30 - (K - 1));
        assert_eq!(upstream_repeat_len(&graph, &merge), 0);
    }

    #[test]
    fn repeat_len_stops_at_source_and_cap() {
        let mut rng = StdRng::seed_from_u64(6);
        let short = random_seq(&mut rng, 50);
        let graph = graph_from(&[(short.clone(), 1)]);
        // 50 bases -> nodes at offsets 0..=30; the source has no in-edges.
        assert_eq!(upstream_repeat_len(&graph, &node_of(&short)), 30);

        let long = random_seq(&mut rng, 400);
        let graph = graph_from(&[(long.clone(), 1)]);
        assert_eq!(upstream_repeat_len(&graph, &node_of(&long)), REPEAT_LEN_CAP);
    }
}
