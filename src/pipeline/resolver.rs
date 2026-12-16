//! Branch resolvers: decide at a branching node whether the current contig
//! continues along one outgoing branch or is cut.
//!
//! The traversal calls `BranchResolver::choose` at every branching node
//! (`out_degree >= 2`) a walk reaches, except nodes flagged
//! `unknown_successor`, which always cut (REQ050); it is called after the
//! analyzer (when present). Returning `Some(base_idx)` continues the contig
//! along `out_edges[base_idx]`; the branching node still goes to the
//! branching-node queue (REQ046), so the other branches become contigs of
//! their own.
//! Returning `None` cuts the contig, as the classic assembler does.
//!
//! Resolvers only consider branches that pass the same coverage filter as
//! the training data (`min_branch_coverage`); with fewer than two such
//! branches every resolver cuts.

use std::collections::HashSet;

use anyhow::Result;

use super::decision_log::{Decision, DecisionLog};
use super::junction_features::{covered_branches, Branch};
use super::training_data::{find_ground_truth, GroundTruth, TrainingDataConfig};
use crate::core::graph::DeBruijnGraph;
use crate::core::kmer::{NodeId, INDEX_TO_BASE};

/// Strategy interface for choosing a branch at a branching node.
pub trait BranchResolver {
    /// Short name for logs and CLI output.
    fn name(&self) -> &'static str;

    /// Pick the branch that continues the current contig.
    ///
    /// # Arguments
    /// - `graph` - the graph being traversed
    /// - `node_id` - the branching node (out_degree >= 2)
    /// - `context` - the contig assembled so far; it ends with the branching
    ///   node's (k-1)-mer
    ///
    /// # Returns
    /// `Some(base_idx)` (0-3 for A/C/G/T, an index into the node's
    /// `out_edges`) to continue, `None` to cut the contig here.
    fn choose(
        &mut self,
        graph: &DeBruijnGraph,
        node_id: &NodeId,
        context: &str,
    ) -> Result<Option<usize>>;

    /// Summary for the log after the traversal (counters); `None` when the
    /// resolver has nothing to report.
    fn summary(&self) -> Option<String> {
        None
    }

    /// The decision log of `--decision-log`, if this resolver writes one.
    fn decision_log(&self) -> Option<&DecisionLog> {
        None
    }

    /// Mutable access to the decision log, if this resolver writes one.
    fn decision_log_mut(&mut self) -> Option<&mut DecisionLog> {
        None
    }

    /// Called once after the traversal, before `summary`; flushes the
    /// decision log of resolvers that keep one.
    ///
    /// # Errors
    /// The decision log cannot be written.
    fn finish(&mut self) -> Result<()> {
        Ok(())
    }
}

/// Branches of `node_id` that pass the coverage filter, or `None` when fewer
/// than two do (not a junction in the sense of the training data).
fn candidate_branches(
    graph: &DeBruijnGraph,
    node_id: &NodeId,
    min_branch_coverage: u32,
) -> Option<Vec<Branch>> {
    let node = graph.nodes.get(node_id)?;
    // branch_len 0: resolvers here need coverages only, not sequences.
    let covered = covered_branches(graph, node, min_branch_coverage, 0);
    (covered.branches.len() >= 2).then_some(covered.branches)
}

/// Always cuts: the classic assembler, and the baseline for comparisons.
pub struct CutResolver;

impl BranchResolver for CutResolver {
    fn name(&self) -> &'static str {
        "cut"
    }

    fn choose(&mut self, _: &DeBruijnGraph, _: &NodeId, _: &str) -> Result<Option<usize>> {
        Ok(None)
    }
}

/// Follows the branch with the highest coverage; cuts on a tie for the
/// maximum, so it never guesses.
pub struct MaxCoverageResolver {
    min_branch_coverage: u32,
}

impl MaxCoverageResolver {
    /// Use the coverage filter of the training-data configuration `cfg`.
    pub fn new(cfg: &TrainingDataConfig) -> Self {
        Self {
            min_branch_coverage: cfg.min_branch_coverage,
        }
    }
}

impl BranchResolver for MaxCoverageResolver {
    fn name(&self) -> &'static str {
        "maxcov"
    }

    fn choose(
        &mut self,
        graph: &DeBruijnGraph,
        node_id: &NodeId,
        _context: &str,
    ) -> Result<Option<usize>> {
        let Some(branches) = candidate_branches(graph, node_id, self.min_branch_coverage) else {
            return Ok(None);
        };
        let max = branches.iter().map(|b| b.coverage).max().unwrap_or(0);
        let mut best = branches.iter().filter(|b| b.coverage == max);
        Ok(match (best.next(), best.next()) {
            (Some(b), None) => Some(b.base_idx),
            _ => None,
        })
    }
}

/// Counters of `OracleResolver` with a decision log.
///
/// A junction reached by several incoming paths is decided once per arrival,
/// as in `ModelStats`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OracleStats {
    /// Decisions at junctions with at least two candidates.
    pub decided: usize,
    /// Distinct junctions among `decided`.
    pub junctions: usize,
    /// Decisions labeled `Known` (followed).
    pub known: usize,
    /// Decisions labeled `Ambiguous` (cut).
    pub ambiguous: usize,
    /// Decisions labeled `NotFound` (cut).
    pub not_found: usize,
    /// Calls with fewer than two candidates after the coverage filter (cut).
    pub too_few_candidates: usize,
}

/// Decision log of `OracleResolver` with its counters.
struct OracleLog {
    log: DecisionLog,
    stats: OracleStats,
    seen: HashSet<NodeId>,
}

impl OracleLog {
    fn record(&mut self, decision: &Decision, label: &GroundTruth) -> Result<()> {
        let s = &mut self.stats;
        s.decided += 1;
        if self.seen.insert(decision.node_id.clone()) {
            s.junctions += 1;
        }
        match label {
            GroundTruth::Known { .. } => s.known += 1,
            GroundTruth::Ambiguous => s.ambiguous += 1,
            GroundTruth::NotFound => s.not_found += 1,
        }
        self.log.record(decision, label)
    }
}

/// Follows the branch that the reference genome labels as correct, using the
/// same labeling as the training data (`find_ground_truth` on the last
/// `context_len` bases of the contig). Cuts when the label is `Ambiguous` or
/// `NotFound`. A reference for join correctness given the same context, not
/// an upper bound for contig-level metrics such as N50 or NGA50 (the oracle's
/// N50 can be lower than the model's).
pub struct OracleResolver {
    reference: String,
    min_branch_coverage: u32,
    context_len: usize,
    log: Option<OracleLog>,
}

impl OracleResolver {
    /// Label branching nodes against `reference` with the coverage filter and
    /// context window of the training-data configuration `cfg`.
    pub fn new(reference: String, cfg: &TrainingDataConfig) -> Self {
        Self {
            reference,
            min_branch_coverage: cfg.min_branch_coverage,
            context_len: cfg.context_len,
            log: None,
        }
    }

    /// Write every decision to `log` and count them (`stats`, REQ055).
    pub fn with_decision_log(mut self, log: DecisionLog) -> Self {
        self.log = Some(OracleLog {
            log,
            stats: OracleStats::default(),
            seen: HashSet::new(),
        });
        self
    }

    /// Counters collected so far; `None` without a decision log.
    pub fn stats(&self) -> Option<OracleStats> {
        self.log.as_ref().map(|l| l.stats)
    }
}

impl BranchResolver for OracleResolver {
    fn name(&self) -> &'static str {
        "oracle"
    }

    fn choose(
        &mut self,
        graph: &DeBruijnGraph,
        node_id: &NodeId,
        context: &str,
    ) -> Result<Option<usize>> {
        let Some(branches) = candidate_branches(graph, node_id, self.min_branch_coverage) else {
            if let Some(l) = &mut self.log {
                l.stats.too_few_candidates += 1;
            }
            return Ok(None);
        };
        let ctx = &context[context.len().saturating_sub(self.context_len)..];
        let available: Vec<u8> = branches
            .iter()
            .map(|b| INDEX_TO_BASE[b.base_idx] as u8)
            .collect();
        let label = find_ground_truth(ctx, &self.reference, &available);
        let chosen = match label {
            GroundTruth::Known { base_char, .. } => {
                INDEX_TO_BASE.iter().position(|&c| c == base_char)
            }
            GroundTruth::Ambiguous | GroundTruth::NotFound => None,
        };
        if let Some(l) = &mut self.log {
            let decision = Decision {
                resolver: "oracle",
                node_id,
                contig_len: context.len(),
                context: ctx,
                candidates: &available,
                scores: &[],
                margin: None,
                chosen: chosen.map(|i| INDEX_TO_BASE[i] as u8),
            };
            l.record(&decision, &label)?;
        }
        Ok(chosen)
    }

    fn summary(&self) -> Option<String> {
        let l = self.log.as_ref()?;
        let s = l.stats;
        Some(format!(
            "Oracle: {} decisions at {} junctions (Known {}, Ambiguous {}, NotFound {}), \
             cut with < 2 candidates {}\n{}",
            s.decided,
            s.junctions,
            s.known,
            s.ambiguous,
            s.not_found,
            s.too_few_candidates,
            l.log.summary()
        ))
    }

    fn decision_log(&self) -> Option<&DecisionLog> {
        self.log.as_ref().map(|l| &l.log)
    }

    fn decision_log_mut(&mut self) -> Option<&mut DecisionLog> {
        self.log.as_mut().map(|l| &mut l.log)
    }

    fn finish(&mut self) -> Result<()> {
        self.log.as_mut().map_or(Ok(()), |l| l.log.finish())
    }
}

/// Whether the context window `ctx` (the last at most `context_len` bases,
/// ending with the junction node) lies entirely inside a repeat: no node of
/// the window after the first has in-degree >= 2, and the first node is not
/// a source (in-degree 0). A window shorter than k - 1 is never inside.
pub fn context_inside_repeat(graph: &DeBruijnGraph, ctx: &str) -> bool {
    let k1 = graph.k - 1;
    let bytes = ctx.as_bytes();
    if bytes.len() < k1 {
        return false;
    }
    let in_degree = |p: usize| {
        graph
            .nodes
            .get(&NodeId::encode(&bytes[p..p + k1]))
            .map(|n| n.in_degree)
    };
    if in_degree(0) == Some(0) {
        return false;
    }
    !(1..=bytes.len() - k1).any(|p| in_degree(p).is_some_and(|d| d >= 2))
}

/// Wraps another resolver and cuts at a junction whose context window lies
/// inside a repeat (`context_inside_repeat`, `--cut-inside-repeat`);
/// elsewhere the wrapped resolver decides. A cut decision is not passed to
/// the wrapped resolver, so its counters omit it; when the wrapped resolver
/// writes a decision log, the cut is a row there with choice `repeat`.
pub struct CutInsideRepeat {
    inner: Box<dyn BranchResolver>,
    min_branch_coverage: u32,
    context_len: usize,
    junction_calls: usize,
    cut: usize,
}

impl CutInsideRepeat {
    /// Wrap `inner`, with the coverage filter and context window of `cfg`.
    pub fn new(mut inner: Box<dyn BranchResolver>, cfg: &TrainingDataConfig) -> Self {
        if let Some(log) = inner.decision_log_mut() {
            log.track_cut_inside_repeat();
        }
        Self {
            inner,
            min_branch_coverage: cfg.min_branch_coverage,
            context_len: cfg.context_len,
            junction_calls: 0,
            cut: 0,
        }
    }

    /// Decisions at junctions so far, and how many of them were cut here.
    pub fn counts(&self) -> (usize, usize) {
        (self.junction_calls, self.cut)
    }
}

impl BranchResolver for CutInsideRepeat {
    fn name(&self) -> &'static str {
        self.inner.name()
    }

    fn choose(
        &mut self,
        graph: &DeBruijnGraph,
        node_id: &NodeId,
        context: &str,
    ) -> Result<Option<usize>> {
        if let Some(branches) = candidate_branches(graph, node_id, self.min_branch_coverage) {
            self.junction_calls += 1;
            let ctx = &context[context.len().saturating_sub(self.context_len)..];
            if context_inside_repeat(graph, ctx) {
                self.cut += 1;
                let resolver = self.inner.name();
                if let Some(log) = self.inner.decision_log_mut() {
                    let candidates: Vec<u8> = branches
                        .iter()
                        .map(|b| INDEX_TO_BASE[b.base_idx] as u8)
                        .collect();
                    let label = log.label(ctx, &candidates);
                    let decision = Decision {
                        resolver,
                        node_id,
                        contig_len: context.len(),
                        context: ctx,
                        candidates: &candidates,
                        scores: &[],
                        margin: None,
                        chosen: None,
                    };
                    log.record_cut_inside_repeat(&decision, &label)?;
                }
                return Ok(None);
            }
        }
        self.inner.choose(graph, node_id, context)
    }

    fn summary(&self) -> Option<String> {
        let labels = self
            .inner
            .decision_log()
            .and_then(DecisionLog::repeat_cuts)
            .map_or_else(String::new, |[k, a, n]| {
                format!(" (label Known {k}, Ambiguous {a}, NotFound {n})")
            });
        let line = format!(
            "Cut inside repeat: {} of {} decisions{labels}",
            self.cut, self.junction_calls
        );
        Some(match self.inner.summary() {
            Some(inner) => format!("{inner}\n{line}"),
            None => line,
        })
    }

    fn finish(&mut self) -> Result<()> {
        self.inner.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infra::io::{join_records, DnaRead};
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

    /// Sorted contig sequences of a traversal with `resolver`.
    fn contigs(graph: &DeBruijnGraph, resolver: &mut dyn BranchResolver) -> Vec<String> {
        let mut out: Vec<String> = graph
            .traverse(&mut None, resolver)
            .unwrap()
            .into_iter()
            .map(|c| c.sequence)
            .collect();
        out.sort();
        out
    }

    /// Prefix with two tails (A and C) of the given read multiplicities.
    fn split_graph(seed: u64, copies_a: usize, copies_c: usize) -> (DeBruijnGraph, [String; 3]) {
        let mut rng = StdRng::seed_from_u64(seed);
        let prefix = random_seq(&mut rng, 60);
        let tail_a = format!("A{}", random_seq(&mut rng, 39));
        let tail_c = format!("C{}", random_seq(&mut rng, 39));
        let graph = graph_from(&[
            (format!("{prefix}{tail_a}"), copies_a),
            (format!("{prefix}{tail_c}"), copies_c),
        ]);
        (graph, [prefix, tail_a, tail_c])
    }

    #[test]
    fn cut_resolver_never_continues() {
        let (graph, [prefix, ..]) = split_graph(1, 3, 2);
        assert_eq!(
            CutResolver
                .choose(&graph, &node_of(&prefix), &prefix)
                .unwrap(),
            None
        );
    }

    #[test]
    fn maxcov_follows_the_branch_with_higher_coverage() {
        let (graph, [prefix, tail_a, tail_c]) = split_graph(2, 3, 2);
        let mut resolver = MaxCoverageResolver::new(&TrainingDataConfig::default());

        let got = contigs(&graph, &mut resolver);

        let node_seq = node_of(&prefix).decode();
        let mut expected = vec![format!("{prefix}{tail_a}"), format!("{node_seq}{tail_c}")];
        expected.sort();
        assert_eq!(got, expected);
    }

    #[test]
    fn maxcov_cuts_on_a_tie() {
        let (graph, _) = split_graph(3, 2, 2);
        let mut resolver = MaxCoverageResolver::new(&TrainingDataConfig::default());

        assert_eq!(
            contigs(&graph, &mut resolver),
            contigs(&graph, &mut CutResolver)
        );
        assert_eq!(contigs(&graph, &mut resolver).len(), 3);
    }

    #[test]
    fn maxcov_ignores_branches_below_min_coverage() {
        // Coverage 3 vs 1: one branch passes the filter, so the node is no junction and the contig is cut.
        let (graph, [prefix, ..]) = split_graph(4, 3, 1);
        let mut resolver = MaxCoverageResolver::new(&TrainingDataConfig::default());
        assert_eq!(
            resolver.choose(&graph, &node_of(&prefix), &prefix).unwrap(),
            None
        );
    }

    /// Genome with a 30 bp repeat in two copies; each copy is preceded by
    /// its own unique upstream sequence and followed by its own tail (A after
    /// copy 1, C after copy 2). Returns the genome and the two copies with
    /// their upstream sequence and tail.
    ///
    /// The genome starts with `start` (5 bases) and the repeat with
    /// `repeat_first`; these fix whether the genome's source node sorts
    /// before or after the repeat's convergence point.
    fn two_copy_genome(start: &str, repeat_first: char) -> (String, [String; 2]) {
        let mut rng = StdRng::seed_from_u64(9);
        let repeat = format!("{repeat_first}{}", random_seq(&mut rng, 29));
        let f1 = format!("{start}{}A", random_seq(&mut rng, 194));
        let f2 = format!("{}C", random_seq(&mut rng, 199));
        let t1 = format!("A{}", random_seq(&mut rng, 199));
        let t2 = format!("C{}", random_seq(&mut rng, 199));
        let copy1 = format!("{f1}{repeat}{t1}");
        let copy2 = format!("{f2}{repeat}{t2}");
        let joined1 = format!("{}{repeat}{}", &f1[f1.len() - 50..], &t1[..50]);
        let joined2 = format!("{}{repeat}{}", &f2[f2.len() - 50..], &t2[..50]);
        (format!("{copy1}{copy2}"), [joined1, joined2])
    }

    /// Overlapping exact reads covering the whole genome, twice (coverage >= 2).
    fn tiled_graph(genome: &str) -> DeBruijnGraph {
        let reads: Vec<(String, usize)> = (0..=genome.len() - 100)
            .step_by(10)
            .map(|i| (genome[i..i + 100].to_string(), 2))
            .collect();
        graph_from(&reads)
    }

    /// The oracle joins the repeat with the tail of the copy it was entered
    /// from, and no contig is chimeric.
    fn assert_oracle_joins(start: &str, repeat_first: char) {
        let (genome, [joined1, joined2]) = two_copy_genome(start, repeat_first);
        let graph = tiled_graph(&genome);
        let mut oracle = OracleResolver::new(genome.clone(), &TrainingDataConfig::default());

        let got = contigs(&graph, &mut oracle);

        for c in &got {
            assert!(genome.contains(c.as_str()), "chimeric contig {c}");
        }
        assert!(
            got.iter()
                .any(|c| c.contains(joined1.as_str()) || c.contains(joined2.as_str())),
            "repeat was not joined: {got:?}"
        );
        assert!(got.len() < contigs(&graph, &mut CutResolver).len());
    }

    #[test]
    fn oracle_joins_a_repeat_when_the_source_sorts_first() {
        assert_oracle_joins("AAAAA", 'T');
    }

    #[test]
    fn oracle_joins_a_repeat_when_the_merge_node_sorts_first() {
        // The repeat's convergence point sorts first; pass 1 must still enter the repeat from its unique upstream sequence.
        let (genome, _) = two_copy_genome("TTTTT", 'A');
        let merge = NodeId::encode(&genome.as_bytes()[200..200 + K - 1]);
        let source = NodeId::encode(&genome.as_bytes()[..K - 1]);
        assert!(merge < source);
        assert_oracle_joins("TTTTT", 'A');
    }

    #[test]
    fn oracle_picks_the_tail_of_the_copy_in_the_context() {
        let (genome, _) = two_copy_genome("AAAAA", 'T');
        let graph = tiled_graph(&genome);
        let mut oracle = OracleResolver::new(genome.clone(), &TrainingDataConfig::default());
        // Copy 1 is genome[0..430], copy 2 genome[430..860]; the repeat is the 30 bases before each tail.
        let ctx1 = &genome[100..230];
        let ctx2 = &genome[530..660];
        let split = node_of(ctx1);
        assert_eq!(split, node_of(ctx2));

        assert_eq!(oracle.choose(&graph, &split, ctx1).unwrap(), Some(0)); // A
        assert_eq!(oracle.choose(&graph, &split, ctx2).unwrap(), Some(1)); // C
    }

    #[test]
    fn oracle_cuts_when_the_context_is_inside_the_repeat() {
        let (genome, _) = two_copy_genome("AAAAA", 'T');
        let graph = tiled_graph(&genome);
        let mut oracle = OracleResolver::new(genome.clone(), &TrainingDataConfig::default());
        // A context of repeat bases only matches both copies: Ambiguous, so the oracle cuts.
        let repeat = &genome[200..230];
        let split = node_of(repeat);
        assert_eq!(graph.nodes[&split].out_degree, 2);

        assert_eq!(oracle.choose(&graph, &split, repeat).unwrap(), None);
    }

    #[test]
    fn oracle_counts_its_labels_with_a_decision_log() {
        let (genome, _) = two_copy_genome("AAAAA", 'T');
        let graph = tiled_graph(&genome);
        let dir = tempfile::tempdir().unwrap();
        let log = DecisionLog::create(&dir.path().join("oracle.tsv"), genome.clone()).unwrap();
        let mut oracle = OracleResolver::new(genome.clone(), &TrainingDataConfig::default())
            .with_decision_log(log);
        let ctx1 = &genome[100..230];
        let repeat = &genome[200..230];
        let split = node_of(repeat);
        // The split node's (k-1)-mer alone, with an upstream base found nowhere in the genome.
        let unknown = format!("{}{}", "G".repeat(40), &repeat[repeat.len() - (K - 1)..]);
        assert!(!genome.contains(unknown.as_str()));
        // Inside copy 1's unique tail: out-degree 1, fewer than two candidates.
        let plain = &genome[250..300];

        assert_eq!(oracle.choose(&graph, &split, ctx1).unwrap(), Some(0));
        assert_eq!(oracle.choose(&graph, &split, repeat).unwrap(), None);
        assert_eq!(oracle.choose(&graph, &split, &unknown).unwrap(), None);
        assert_eq!(oracle.choose(&graph, &node_of(plain), plain).unwrap(), None);

        assert_eq!(
            oracle.stats(),
            Some(OracleStats {
                decided: 3,
                junctions: 1,
                known: 1,
                ambiguous: 1,
                not_found: 1,
                too_few_candidates: 1,
            })
        );
    }

    #[test]
    fn oracle_decision_log_keeps_the_contigs() {
        let (genome, _) = two_copy_genome("AAAAA", 'T');
        let graph = tiled_graph(&genome);
        let cfg = TrainingDataConfig::default();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("oracle.tsv");
        let log = DecisionLog::create(&path, genome.clone()).unwrap();
        let mut plain = OracleResolver::new(genome.clone(), &cfg);
        let mut logged = OracleResolver::new(genome.clone(), &cfg).with_decision_log(log);

        assert_eq!(contigs(&graph, &mut plain), contigs(&graph, &mut logged));
        logged.finish().unwrap();
        assert_eq!((plain.stats(), plain.summary()), (None, None));
        let s = logged.stats().unwrap();
        assert!(s.known > 0, "{s:?}");

        let text = std::fs::read_to_string(&path).unwrap();
        let rows: Vec<Vec<&str>> = text
            .lines()
            .skip(1)
            .map(|l| l.split('\t').collect())
            .collect();
        assert_eq!(rows.len(), s.decided);
        for r in &rows {
            assert_eq!(r[0], "oracle");
            let expected = if r[9].len() == 1 { r[9] } else { "-" };
            assert_eq!(r[8], expected, "{r:?}");
        }
        let summary = logged.summary().unwrap();
        assert!(
            summary.starts_with(&format!(
                "Oracle: {} decisions at {} junctions (Known {}, Ambiguous {}, NotFound {}), \
                 cut with < 2 candidates {}\nDecision log: {} rows",
                s.decided,
                s.junctions,
                s.known,
                s.ambiguous,
                s.not_found,
                s.too_few_candidates,
                s.decided
            )),
            "{summary}"
        );
    }

    #[test]
    fn repeat_rule_cuts_a_window_without_a_convergence_point() {
        let (genome, _) = two_copy_genome("AAAAA", 'T');
        let graph = tiled_graph(&genome);
        // Copy 1: unique upstream genome[0..200], repeat genome[200..230], tails from 230.
        let merge = NodeId::encode(&genome.as_bytes()[200..200 + K - 1]);
        assert_eq!(graph.nodes[&merge].in_degree, 2);
        // The window holds the convergence point (position 1 onward): not inside.
        assert!(!context_inside_repeat(&graph, &genome[199..230]));
        // Only repeat bases after the convergence point: inside.
        assert!(context_inside_repeat(&graph, &genome[200..230]));
        assert!(context_inside_repeat(&graph, &genome[205..230]));
        // A window starting at the genome's source is never inside.
        let source = &genome[..K - 1];
        assert_eq!(graph.nodes[&NodeId::encode(source.as_bytes())].in_degree, 0);
        assert!(!context_inside_repeat(&graph, &genome[..30]));
        // Shorter than k - 1.
        assert!(!context_inside_repeat(&graph, &genome[205..210]));
    }

    #[test]
    fn cut_inside_repeat_cuts_only_repeat_windows() {
        let (genome, _) = two_copy_genome("AAAAA", 'T');
        let graph = tiled_graph(&genome);
        let cfg = TrainingDataConfig::default();
        let oracle = OracleResolver::new(genome.clone(), &cfg);
        let mut wrapped = CutInsideRepeat::new(Box::new(oracle), &cfg);
        let split = node_of(&genome[200..230]);

        // Upstream unique sequence in the window: the oracle decides (copy 1 -> A).
        assert_eq!(
            wrapped.choose(&graph, &split, &genome[100..230]).unwrap(),
            Some(0)
        );
        // Repeat-only window: cut before the oracle is asked.
        assert_eq!(
            wrapped.choose(&graph, &split, &genome[200..230]).unwrap(),
            None
        );
        // Not a junction: counted by neither.
        let plain = &genome[250..300];
        assert_eq!(
            wrapped.choose(&graph, &node_of(plain), plain).unwrap(),
            None
        );
        assert_eq!(wrapped.counts(), (2, 1));
        assert_eq!(wrapped.name(), "oracle");
        assert_eq!(
            wrapped.summary().unwrap(),
            "Cut inside repeat: 1 of 2 decisions"
        );
    }

    #[test]
    fn record_boundary_is_crossed_by_no_kmer_label_or_oracle() {
        let mut rng = StdRng::seed_from_u64(21);
        let repeat = random_seq(&mut rng, 30);
        // Record 1 has the repeat twice inside (followed by A and C) and ends with it; record 2 starts with A.
        let r1 = format!(
            "{}{repeat}A{}{repeat}C{}{repeat}",
            random_seq(&mut rng, 100),
            random_seq(&mut rng, 100),
            random_seq(&mut rng, 100)
        );
        let r2 = format!("A{}", random_seq(&mut rng, 200));
        let joined = String::from_utf8(join_records(&[
            DnaRead::new("chr", r1.clone()),
            DnaRead::new("p", r2.clone()),
        ]))
        .unwrap();
        assert_eq!(joined, format!("{r1}N{r2}"));

        // No k-mer spans the N: every edge is in a contig, and every contig lies in one record.
        let graph = tiled_graph(&joined);
        for c in contigs(&graph, &mut CutResolver) {
            assert!(
                r1.contains(&c) || r2.contains(&c),
                "contig crosses the boundary: {c}"
            );
        }

        // The end of record 1 is a junction (A and C from the inner copies); its
        // context occurs only there, followed by N, so it has no label.
        let end = node_of(&r1);
        assert_eq!(graph.nodes[&end].out_degree, 2);
        assert!(graph.nodes[&end].unknown_successor);
        let ctx = &r1[r1.len() - 100..];
        assert_eq!(
            find_ground_truth(ctx, &joined, b"AC"),
            GroundTruth::NotFound
        );
        let cfg = TrainingDataConfig::default();
        let mut oracle = OracleResolver::new(joined.clone(), &cfg);
        assert_eq!(oracle.choose(&graph, &end, ctx).unwrap(), None);
        // Joined without the separator, the label would come from record 2.
        let glued = format!("{r1}{r2}");
        assert!(matches!(
            find_ground_truth(ctx, &glued, b"AC"),
            GroundTruth::Known { base: b'A', .. }
        ));
        let mut glued_oracle = OracleResolver::new(glued, &cfg);
        assert_eq!(glued_oracle.choose(&graph, &end, ctx).unwrap(), Some(0));

        // A read ending exactly on the N: its k-mers stop before the N, and the
        // node before the N is flagged.
        let read = &joined[r1.len() - 59..=r1.len()];
        assert!(read.ends_with('N'));
        let single = graph_from(&[(read.to_string(), 2)]);
        assert_eq!(single.edge_count(), 59 - K + 1);
        assert!(single.nodes[&end].unknown_successor);
    }

    #[test]
    fn cut_inside_repeat_logs_its_cuts_with_the_reference_label() {
        let (genome, _) = two_copy_genome("AAAAA", 'T');
        let graph = tiled_graph(&genome);
        let cfg = TrainingDataConfig::default();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("log.tsv");
        let log = DecisionLog::create(&path, genome.clone()).unwrap();
        let oracle = OracleResolver::new(genome.clone(), &cfg).with_decision_log(log);
        let mut wrapped = CutInsideRepeat::new(Box::new(oracle), &cfg);
        let split = node_of(&genome[200..230]);

        assert_eq!(
            wrapped.choose(&graph, &split, &genome[100..230]).unwrap(),
            Some(0)
        );
        let inside = &genome[200..230];
        assert_eq!(wrapped.choose(&graph, &split, inside).unwrap(), None);
        wrapped.finish().unwrap();

        let text = std::fs::read_to_string(&path).unwrap();
        let rows: Vec<&str> = text.lines().skip(1).collect();
        assert_eq!(rows.len(), 2);
        assert!(rows[0].contains("\tA\tA\t"), "{}", rows[0]);
        let label = find_ground_truth(inside, &genome, b"AC");
        assert_eq!(label, GroundTruth::Ambiguous);
        assert_eq!(
            rows[1],
            format!(
                "oracle\t{}\t30\t30\t2\tAC\tNA\tNA\trepeat\tambiguous\t{inside}",
                split.decode()
            )
        );
        let summary = wrapped.summary().unwrap();
        assert!(
            summary.ends_with(
                "Cut inside repeat: 1 of 2 decisions (label Known 0, Ambiguous 1, NotFound 0)"
            ),
            "{summary}"
        );
        assert!(
            summary.contains("; cut inside repeat 1: Known 0, Ambiguous 1, NotFound 0)"),
            "{summary}"
        );
    }
}
