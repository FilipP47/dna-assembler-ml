//! De Bruijn graph construction from reads and greedy Eulerian traversal.
//!
//! ## Building
//! For every read, slide a window of width k and insert each k-mer:
//!   • New k-mer -> create edge + update source/destination nodes.
//!   • Seen k-mer -> increment coverage on the existing edge (no duplicates).
//!
//! ## Traversal
//! Greedy contig extraction:
//!   Pass 1 - Start from every node where `in_degree != 1` (sources and
//!             convergence points). For each unvisited outgoing edge, walk
//!             forward appending the last base of each k-mer until:
//!               - dead end   (out_degree == 0) -> end of contig
//!               - junction   (out_degree  > 1) -> cut contig here
//!               - cycle      (edge already visited)
//!   Splits - A junction where a contig was cut goes into a FIFO queue.
//!             After pass 1 every queued junction starts one contig per
//!             unvisited outgoing edge (in base order A, C, G, T), so each
//!             branch is walked from its first edge. Junctions reached while
//!             draining the queue are appended to it.
//!   Pass 2 - Pick up any edges still unvisited (pure cycles); junctions
//!             cut there are drained the same way.
//!
//! Start points are visited sorted by key, not in `HashMap` order, so the
//! same reads always give the same contigs in the same order.

use anyhow::Result;
use std::collections::{HashMap, HashSet, VecDeque};

use super::{edge::DeBruijnEdge, node::DeBruijnNode};
use crate::core::contig::Contig;
use crate::{
    core::kmer::{KmerKey, NodeId, INDEX_TO_BASE},
    infra::io::DnaRead,
    pipeline::analysis::{features::JunctionContext, traits::JunctionAnalyzer},
};

/// The de Bruijn graph: a directed multigraph where nodes are (k-1)-mers
/// and edges are k-mers, weighted by sequencing coverage.
pub struct DeBruijnGraph {
    /// All nodes indexed by their (k-1)-mer NodeId.
    pub nodes: HashMap<NodeId, DeBruijnNode>,

    /// All edges indexed by their k-mer KmerKey.
    pub edges: HashMap<KmerKey, DeBruijnEdge>,

    /// The k value used during construction.
    pub k: usize,
}

impl DeBruijnGraph {
    /// Build the de Bruijn graph from a slice of DNA reads.
    ///
    /// Reads shorter than `k` are silently skipped.
    /// K-mer windows containing non-ACGT bases (e.g. 'N') are silently skipped.
    pub fn build(reads: &[DnaRead], k: usize) -> Result<Self> {
        anyhow::ensure!(k >= 2, "k must be at least 2");

        let mut graph = DeBruijnGraph {
            nodes: HashMap::new(),
            edges: HashMap::new(),
            k,
        };

        for read in reads {
            let seq = read.sequence.as_bytes();
            if seq.len() < k {
                continue;
            }

            for i in 0..=(seq.len() - k) {
                let window = &seq[i..i + k];
                if window
                    .iter()
                    .any(|&b| !matches!(b, b'A' | b'a' | b'C' | b'c' | b'G' | b'g' | b'T' | b't'))
                {
                    continue;
                }
                graph.insert_kmer(window);
            }
        }

        Ok(graph)
    }

    /// Insert a single k-mer into the graph.
    ///
    /// If the edge already exists, increment its coverage.
    /// Otherwise, create the edge and update both endpoint nodes.
    fn insert_kmer(&mut self, kmer_seq: &[u8]) {
        let edge_key = KmerKey::encode(kmer_seq);

        if let Some(edge) = self.edges.get_mut(&edge_key) {
            edge.coverage += 1;
            return;
        }

        let prefix = edge_key.prefix_node();
        let suffix = edge_key.suffix_node();
        let last_idx = edge_key.last_base_idx();
        let first_idx = edge_key.first_base_idx();

        {
            let src = self.nodes.entry(prefix.clone()).or_default();
            src.add_out_edge(last_idx, edge_key.clone());
        }

        {
            let dst = self.nodes.entry(suffix.clone()).or_default();
            dst.add_in_edge(first_idx, edge_key.clone());
        }

        self.edges
            .insert(edge_key, DeBruijnEdge::new(prefix, suffix));
    }

    /// Total number of nodes (distinct (k-1)-mers).
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Total number of edges (distinct k-mers).
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    /// Number of nodes with out-degree > 1 (branching points).
    pub fn junction_count(&self) -> usize {
        self.nodes.values().filter(|n| n.is_junction()).count()
    }

    /// Print a brief graph summary to stdout.
    pub fn print_stats(&self) {
        println!("Graph stats:");
        println!("  k            = {}", self.k);
        println!("  Nodes        = {}", self.node_count());
        println!("  Edges        = {}", self.edge_count());
        println!("  Junctions    = {}", self.junction_count());
    }

    /// Extract all contigs via greedy Eulerian traversal.
    ///
    /// `analyzer` is called at every junction when `Some`; pass `None` to skip
    /// analysis entirely (no overhead).
    pub fn traverse(&self, analyzer: &mut Option<Box<dyn JunctionAnalyzer>>) -> Vec<Contig> {
        let mut visited: HashSet<KmerKey> = HashSet::new();
        let mut contigs: Vec<Contig> = Vec::new();
        let mut splits: VecDeque<NodeId> = VecDeque::new();

        // Pass 1: start from sources (in_degree == 0) and convergence points
        // (in_degree > 1). A split node with in_degree == 1 is not a start;
        // its branches come from the split queue below.
        let mut start_ids: Vec<NodeId> = self
            .nodes
            .iter()
            .filter(|(_, n)| n.in_degree != 1)
            .map(|(id, _)| id.clone())
            .collect();
        start_ids.sort_unstable();

        for node_id in &start_ids {
            self.extract_from_node(node_id, &mut visited, &mut splits, analyzer, &mut contigs);
        }

        // Branches after every junction cut in pass 1.
        self.drain_splits(&mut visited, &mut splits, analyzer, &mut contigs);

        // Pass 2: pick up any remaining edges (pure cycles).
        let mut remaining: Vec<(KmerKey, NodeId)> = self
            .edges
            .iter()
            .filter(|(k, _)| !visited.contains(k))
            .map(|(k, e)| (k.clone(), e.from.clone()))
            .collect();
        remaining.sort_unstable_by(|a, b| a.0.cmp(&b.0));

        for (edge_key, from_id) in remaining {
            if !visited.contains(&edge_key) {
                let id = contigs.len();
                if let Some(c) =
                    self.extract_contig(&from_id, edge_key, &mut visited, &mut splits, analyzer, id)
                {
                    contigs.push(c);
                }
                self.drain_splits(&mut visited, &mut splits, analyzer, &mut contigs);
            }
        }

        contigs
    }

    /// Start one contig from `node_id` along each unvisited outgoing edge,
    /// in base order (A, C, G, T).
    fn extract_from_node(
        &self,
        node_id: &NodeId,
        visited: &mut HashSet<KmerKey>,
        splits: &mut VecDeque<NodeId>,
        analyzer: &mut Option<Box<dyn JunctionAnalyzer>>,
        contigs: &mut Vec<Contig>,
    ) {
        let node = match self.nodes.get(node_id) {
            Some(n) => n,
            None => return,
        };
        for edge_key in node.out_edges.iter().flatten() {
            if !visited.contains(edge_key) {
                let id = contigs.len();
                if let Some(c) =
                    self.extract_contig(node_id, edge_key.clone(), visited, splits, analyzer, id)
                {
                    contigs.push(c);
                }
            }
        }
    }

    /// Start contigs from queued junctions in FIFO order until the queue is
    /// empty, including junctions queued while draining.
    fn drain_splits(
        &self,
        visited: &mut HashSet<KmerKey>,
        splits: &mut VecDeque<NodeId>,
        analyzer: &mut Option<Box<dyn JunctionAnalyzer>>,
        contigs: &mut Vec<Contig>,
    ) {
        while let Some(node_id) = splits.pop_front() {
            self.extract_from_node(&node_id, visited, splits, analyzer, contigs);
        }
    }

    /// Walk an unambiguous path starting from `start_node_id` via `first_edge`
    /// until a dead end, a junction, or a revisited edge is reached.
    ///
    /// A junction that ends the contig is appended to `splits`.
    fn extract_contig(
        &self,
        start_node_id: &NodeId,
        first_edge: KmerKey,
        visited: &mut HashSet<KmerKey>,
        splits: &mut VecDeque<NodeId>,
        analyzer: &mut Option<Box<dyn JunctionAnalyzer>>,
        id: usize,
    ) -> Option<Contig> {
        let _node_len = self.k - 1;

        let mut sequence = start_node_id.decode();
        let mut total_coverage: u64 = 0;
        let mut edge_count: usize = 0;

        let mut current_edge = first_edge;

        loop {
            // Cycle guard: stop if this edge was already visited in a previous contig.
            if visited.contains(&current_edge) {
                break;
            }

            let (to_node_id, coverage) = {
                let edge = self.edges.get(&current_edge)?;
                (edge.to.clone(), edge.coverage)
            };

            let last_char = INDEX_TO_BASE[current_edge.last_base_idx()];
            sequence.push(last_char);
            total_coverage += u64::from(coverage);
            edge_count += 1;

            visited.insert(current_edge);

            let (out_degree, in_degree, branch_coverage, next_edge) = {
                let next_node = match self.nodes.get(&to_node_id) {
                    Some(n) => n,
                    None => break,
                };

                let branch_cov: [Option<u32>; 4] = std::array::from_fn(|i| {
                    next_node.out_edges[i]
                        .as_ref()
                        .and_then(|ek| self.edges.get(ek).map(|e| e.coverage))
                });

                let next = if next_node.out_degree == 1 {
                    next_node.single_out_edge().cloned()
                } else {
                    None
                };

                (next_node.out_degree, next_node.in_degree, branch_cov, next)
            };

            match out_degree {
                0 => break,

                1 => match next_edge {
                    Some(key) => current_edge = key,
                    None => break,
                },

                _ => {
                    if let Some(ref mut a) = analyzer {
                        let ctx = JunctionContext::new(
                            to_node_id.clone(),
                            edge_count,
                            out_degree,
                            in_degree,
                            branch_coverage,
                            sequence.clone(),
                            id,
                        );
                        a.analyze(&ctx);
                    }
                    splits.push_back(to_node_id);
                    break;
                }
            }
        }

        if edge_count == 0 {
            return None;
        }

        let avg_coverage = total_coverage as f64 / edge_count as f64;
        Some(Contig::new(id, sequence, avg_coverage, edge_count))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, Rng, SeedableRng};

    const K: usize = 21;

    /// Seeded random ACGT string.
    fn random_seq(rng: &mut StdRng, len: usize) -> String {
        (0..len)
            .map(|_| INDEX_TO_BASE[rng.gen_range(0..4)])
            .collect()
    }

    /// Error-free genome with a 60 bp repeat in three copies, so the graph has
    /// junctions, merge points and several contigs.
    fn genome_with_repeats() -> String {
        let mut rng = StdRng::seed_from_u64(7);
        let repeat = random_seq(&mut rng, 60);
        let mut genome = String::new();
        for _ in 0..3 {
            genome.push_str(&random_seq(&mut rng, 400));
            genome.push_str(&repeat);
        }
        genome.push_str(&random_seq(&mut rng, 400));
        genome
    }

    /// Overlapping exact reads covering the whole genome.
    fn tiled_reads(genome: &str) -> Vec<DnaRead> {
        let (len, step) = (100, 10);
        (0..=genome.len() - len)
            .step_by(step)
            .map(|i| DnaRead::new("r", genome[i..i + len].to_string()))
            .collect()
    }

    /// Contig ids and sequences, in output order.
    fn assemble(reads: &[DnaRead]) -> Vec<(usize, String)> {
        let graph = DeBruijnGraph::build(reads, K).unwrap();
        graph
            .traverse(&mut None)
            .into_iter()
            .map(|c| (c.id, c.sequence))
            .collect()
    }

    #[test]
    fn traversal_is_deterministic_across_graph_builds() {
        let reads = tiled_reads(&genome_with_repeats());
        let first = assemble(&reads);
        assert!(first.len() > 1, "expected several contigs, got {first:?}");
        // Each build gets a fresh HashMap RandomState, so a traversal that
        // follows map order would differ between builds.
        for _ in 0..10 {
            assert_eq!(assemble(&reads), first);
        }
    }

    #[test]
    fn each_branch_after_a_split_is_one_contig() {
        // prefix -> split node (in_degree 1, out_degree 2) -> two unique tails.
        let mut rng = StdRng::seed_from_u64(3);
        let prefix = random_seq(&mut rng, 60);
        let tail_a = format!("A{}", random_seq(&mut rng, 79));
        let tail_c = format!("C{}", random_seq(&mut rng, 79));
        let reads = vec![
            DnaRead::new("a", format!("{prefix}{tail_a}")),
            DnaRead::new("c", format!("{prefix}{tail_c}")),
        ];
        let graph = DeBruijnGraph::build(&reads, K).unwrap();
        let split = NodeId::encode(&prefix.as_bytes()[prefix.len() - (K - 1)..]);
        assert_eq!(
            (
                graph.nodes[&split].in_degree,
                graph.nodes[&split].out_degree
            ),
            (1, 2)
        );

        let mut contigs: Vec<String> = graph
            .traverse(&mut None)
            .into_iter()
            .map(|c| c.sequence)
            .collect();
        contigs.sort();

        // Each branch starts at the split node, so it carries its (k-1)-mer.
        let node_seq = split.decode();
        let mut expected = vec![
            prefix.clone(),
            format!("{node_seq}{tail_a}"),
            format!("{node_seq}{tail_c}"),
        ];
        expected.sort();
        assert_eq!(contigs, expected);
    }
}
