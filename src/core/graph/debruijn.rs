//! De Bruijn graph construction from reads and traversal into contigs.
//!
//! ## Building
//! For every read, slide a window of width k and insert each k-mer
//! (windows with a base outside ACGT are skipped; the (k-1)-mer right before
//! such a base is flagged `unknown_successor`):
//!   - New k-mer -> create edge + update source/destination nodes.
//!   - Seen k-mer -> increment coverage on the existing edge (no duplicates).
//!
//! ## Traversal
//! Every edge ends up in exactly one contig. Contigs start from these
//! nodes, in this order:
//!
//! 1. Pass 1a: every source (`in_degree == 0`), then the branching-node
//!    queue is drained.
//! 2. Pass 1b: every convergence point (`in_degree >= 2`) with an unvisited
//!    outgoing edge, draining the queue after each. A contig that enters a
//!    repeat at its start therefore has the unique sequence before the
//!    repeat in its context; a contig starts inside a repeat only when no
//!    walk reaches it.
//! 3. Pass 2: any edges still unvisited (pure cycles), draining the queue
//!    after each contig.
//!
//! From a start node one contig is walked along each unvisited outgoing
//! edge, appending the last base of each k-mer, until one of:
//!
//! - dead end (`out_degree == 0`): end of the contig;
//! - branching node (`out_degree >= 2`): the analyzer (if any) and then the
//!   branch resolver are called; the contig continues along the chosen
//!   branch or is cut here;
//! - visited edge: end of the contig (cycle guard);
//! - node flagged `unknown_successor`: always cut, without the analyzer or
//!   resolver.
//!
//! Branching-node queue: every branching node and every `unknown_successor`
//! node a contig reaches is appended to a FIFO queue. Draining the queue
//! starts one contig per unvisited outgoing edge of each queued node (in
//! base order A, C, G, T), so each branch is walked from its first edge; a
//! branch already taken by the resolver is visited and skipped. Nodes
//! reached while draining are appended to the same queue.
//!
//! Within each group, start points are visited sorted by key, not in
//! `HashMap` order, so the same reads always give the same contigs in the
//! same order.

use anyhow::Result;
use std::collections::{HashMap, HashSet, VecDeque};

use super::{edge::DeBruijnEdge, node::DeBruijnNode};
use crate::core::contig::Contig;
use crate::{
    core::kmer::{KmerKey, NodeId, INDEX_TO_BASE},
    infra::io::DnaRead,
    pipeline::analysis::{features::JunctionContext, traits::JunctionAnalyzer},
    pipeline::resolver::BranchResolver,
};

/// Mutable state of one traversal, shared by the walk helpers.
struct TraversalState<'a> {
    visited: HashSet<KmerKey>,
    splits: VecDeque<NodeId>,
    contigs: Vec<Contig>,
    analyzer: &'a mut Option<Box<dyn JunctionAnalyzer>>,
    resolver: &'a mut dyn BranchResolver,
}

/// The de Bruijn graph: a directed graph (self-loops possible; no parallel
/// edges, since a k-mer is determined by its two (k-1)-mers) where nodes are
/// (k-1)-mers and edges are k-mers, weighted by sequencing coverage.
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
    /// `k` must be between 2 and 64 (a node is a (k-1)-mer and an edge a
    /// k-mer, both stored in a 64-base `DnaKey`); other values are an error.
    /// Reads shorter than `k` are silently skipped.
    /// K-mer windows containing non-ACGT bases (e.g. 'N') are skipped; the
    /// (k-1)-mer directly before such a base is flagged `unknown_successor`
    /// when it is a node of the graph, so traversal cuts there instead of
    /// following another copy of that (k-1)-mer.
    pub fn build(reads: &[DnaRead], k: usize) -> Result<Self> {
        anyhow::ensure!(
            (2..=64).contains(&k),
            "k must be between 2 and 64 (got {k})"
        );

        let mut graph = DeBruijnGraph {
            nodes: HashMap::new(),
            edges: HashMap::new(),
            k,
        };

        let is_acgt = |b: &u8| matches!(b, b'A' | b'a' | b'C' | b'c' | b'G' | b'g' | b'T' | b't');
        let mut unknown_successor: HashSet<NodeId> = HashSet::new();

        for read in reads {
            let seq = read.sequence.as_bytes();
            if seq.len() < k {
                continue;
            }

            for i in 0..=(seq.len() - k) {
                let window = &seq[i..i + k];
                if !window.iter().all(is_acgt) {
                    continue;
                }
                graph.insert_kmer(window);
            }

            for j in (k - 1)..seq.len() {
                let before = &seq[j - (k - 1)..j];
                if !is_acgt(&seq[j]) && before.iter().all(is_acgt) {
                    unknown_successor.insert(NodeId::encode(before));
                }
            }
        }

        // Applied after all reads, so a node created by a later read is
        // flagged too; a (k-1)-mer that is not a node gets no entry.
        for id in &unknown_successor {
            if let Some(node) = graph.nodes.get_mut(id) {
                node.unknown_successor = true;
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

    /// Number of branching nodes (out-degree >= 2). Unlike the junctions
    /// written to the training CSV (REQ024), no branch-coverage filter is
    /// applied here.
    pub fn branching_node_count(&self) -> usize {
        self.nodes.values().filter(|n| n.is_branching()).count()
    }

    /// Print a brief graph summary to stdout.
    pub fn print_stats(&self) {
        println!("Graph stats:");
        println!("  k            = {}", self.k);
        println!("  Nodes        = {}", self.node_count());
        println!("  Edges        = {}", self.edge_count());
        println!("  Branching    = {}", self.branching_node_count());
    }

    /// Extract all contigs; every edge ends up in exactly one contig (see
    /// the module documentation for the order of start nodes).
    ///
    /// When `Some`, `analyzer` is called each time a walk arrives at a
    /// branching node (out-degree >= 2) not flagged `unknown_successor`; a
    /// node reached by several walks is analyzed once per arrival, and a
    /// start node is not analyzed at the start. Pass `None` to skip analysis
    /// entirely (no overhead). `resolver` then decides whether the contig
    /// continues along one branch or is cut; `CutResolver` cuts at every
    /// branching node.
    ///
    /// # Errors
    /// Returns the first error reported by `resolver`.
    pub fn traverse(
        &self,
        analyzer: &mut Option<Box<dyn JunctionAnalyzer>>,
        resolver: &mut dyn BranchResolver,
    ) -> Result<Vec<Contig>> {
        let mut st = TraversalState {
            visited: HashSet::new(),
            splits: VecDeque::new(),
            contigs: Vec::new(),
            analyzer,
            resolver,
        };

        // Pass 1a: sources (in_degree == 0), then the branches after every
        // branching node they reach. A branching node with in_degree == 1 is
        // never a start; its branches come from the branching-node queue.
        for node_id in self.sorted_nodes(|n| n.in_degree == 0) {
            self.extract_from_node(&node_id, &mut st)?;
        }
        self.drain_splits(&mut st)?;

        // Pass 1b: convergence points (in_degree >= 2) whose outgoing edges no
        // walk has taken yet, e.g. a repeat reachable only through itself.
        // Starting them after 1a means a contig that enters a repeat at its
        // start has the unique sequence before the repeat in its context.
        for node_id in self.sorted_nodes(|n| n.in_degree >= 2) {
            self.extract_from_node(&node_id, &mut st)?;
            self.drain_splits(&mut st)?;
        }

        // Pass 2: pick up any remaining edges (pure cycles).
        let mut remaining: Vec<(KmerKey, NodeId)> = self
            .edges
            .iter()
            .filter(|(k, _)| !st.visited.contains(k))
            .map(|(k, e)| (k.clone(), e.from.clone()))
            .collect();
        remaining.sort_unstable_by(|a, b| a.0.cmp(&b.0));

        for (edge_key, from_id) in remaining {
            if !st.visited.contains(&edge_key) {
                if let Some(c) = self.extract_contig(&from_id, edge_key, &mut st)? {
                    st.contigs.push(c);
                }
                self.drain_splits(&mut st)?;
            }
        }

        Ok(st.contigs)
    }

    /// Ids of the nodes matching `keep`, sorted by key (not `HashMap` order).
    fn sorted_nodes(&self, keep: impl Fn(&DeBruijnNode) -> bool) -> Vec<NodeId> {
        let mut ids: Vec<NodeId> = self
            .nodes
            .iter()
            .filter(|(_, n)| keep(n))
            .map(|(id, _)| id.clone())
            .collect();
        ids.sort_unstable();
        ids
    }

    /// Start one contig from `node_id` along each unvisited outgoing edge,
    /// in base order (A, C, G, T).
    fn extract_from_node(&self, node_id: &NodeId, st: &mut TraversalState) -> Result<()> {
        let node = match self.nodes.get(node_id) {
            Some(n) => n,
            None => return Ok(()),
        };
        for edge_key in node.out_edges.iter().flatten() {
            if !st.visited.contains(edge_key) {
                if let Some(c) = self.extract_contig(node_id, edge_key.clone(), st)? {
                    st.contigs.push(c);
                }
            }
        }
        Ok(())
    }

    /// Start contigs from the branching-node queue in FIFO order until it is
    /// empty, including nodes queued while draining.
    fn drain_splits(&self, st: &mut TraversalState) -> Result<()> {
        while let Some(node_id) = st.splits.pop_front() {
            self.extract_from_node(&node_id, st)?;
        }
        Ok(())
    }

    /// Walk an unambiguous path starting from `start_node_id` via `first_edge`
    /// until a dead end, a revisited edge, an `unknown_successor` node, or a
    /// branching node where the resolver cuts is reached.
    ///
    /// Every branching node and `unknown_successor` node the walk reaches is
    /// appended to the branching-node queue (`st.splits`), so its other
    /// branches are started later. The returned contig gets id
    /// `st.contigs.len()`.
    fn extract_contig(
        &self,
        start_node_id: &NodeId,
        first_edge: KmerKey,
        st: &mut TraversalState,
    ) -> Result<Option<Contig>> {
        let id = st.contigs.len();

        let mut sequence = start_node_id.decode();
        let mut total_coverage: u64 = 0;
        let mut edge_count: usize = 0;

        let mut current_edge = first_edge;

        loop {
            // Cycle guard: stop if this edge was already visited in a previous contig.
            if st.visited.contains(&current_edge) {
                break;
            }

            let (to_node_id, coverage) = match self.edges.get(&current_edge) {
                Some(edge) => (edge.to.clone(), edge.coverage),
                None => return Ok(None),
            };

            let last_char = INDEX_TO_BASE[current_edge.last_base_idx()];
            sequence.push(last_char);
            total_coverage += u64::from(coverage);
            edge_count += 1;

            st.visited.insert(current_edge);

            let (out_degree, in_degree, branch_coverage, next_edge, unknown) = {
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

                (
                    next_node.out_degree,
                    next_node.in_degree,
                    branch_cov,
                    next,
                    next_node.unknown_successor,
                )
            };

            // A read continues this node with a base outside ACGT: the true
            // next base is unknown, so cut. Queue the node so its known
            // branches start from it, not mid-path in pass 2.
            if unknown {
                st.splits.push_back(to_node_id);
                break;
            }

            match out_degree {
                0 => break,

                1 => match next_edge {
                    Some(key) => current_edge = key,
                    None => break,
                },

                _ => {
                    if let Some(ref mut a) = st.analyzer {
                        let ctx = JunctionContext::new(
                            to_node_id.clone(),
                            edge_count,
                            out_degree,
                            in_degree,
                            branch_coverage,
                            sequence.clone(),
                            id,
                        );
                        a.analyze(self, &ctx);
                    }
                    st.splits.push_back(to_node_id.clone());
                    let chosen = st
                        .resolver
                        .choose(self, &to_node_id, &sequence)?
                        .and_then(|i| self.nodes.get(&to_node_id)?.out_edges.get(i)?.clone());
                    match chosen {
                        // An already visited choice ends the contig at the
                        // cycle guard above.
                        Some(key) => current_edge = key,
                        None => break,
                    }
                }
            }
        }

        if edge_count == 0 {
            return Ok(None);
        }

        let avg_coverage = total_coverage as f64 / edge_count as f64;
        Ok(Some(Contig::new(id, sequence, avg_coverage, edge_count)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::resolver::{CutResolver, MaxCoverageResolver, OracleResolver};
    use crate::pipeline::training_data::TrainingDataConfig;
    use rand::{rngs::StdRng, Rng, SeedableRng};

    const K: usize = 21;

    /// Seeded random ACGT string.
    fn random_seq(rng: &mut StdRng, len: usize) -> String {
        (0..len)
            .map(|_| INDEX_TO_BASE[rng.gen_range(0..4)])
            .collect()
    }

    /// Error-free genome with a 60 bp repeat in three copies, so the graph has
    /// branching nodes, convergence points and several contigs.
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
            .traverse(&mut None, &mut CutResolver)
            .unwrap()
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
        // prefix -> branching node (in_degree 1, out_degree 2) -> two unique tails.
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
            .traverse(&mut None, &mut CutResolver)
            .unwrap()
            .into_iter()
            .map(|c| c.sequence)
            .collect();
        contigs.sort();

        // Each branch starts at the branching node, so it carries its (k-1)-mer.
        let node_seq = split.decode();
        let mut expected = vec![
            prefix.clone(),
            format!("{node_seq}{tail_a}"),
            format!("{node_seq}{tail_c}"),
        ];
        expected.sort();
        assert_eq!(contigs, expected);
    }

    /// One instance of every resolver; the oracle labels against `genome`.
    fn all_resolvers(genome: &str) -> Vec<Box<dyn BranchResolver>> {
        let cfg = TrainingDataConfig::default();
        #[allow(unused_mut)]
        let mut resolvers: Vec<Box<dyn BranchResolver>> = vec![
            Box::new(CutResolver),
            Box::new(MaxCoverageResolver::new(&cfg)),
            Box::new(OracleResolver::new(genome.to_string(), &cfg)),
        ];
        #[cfg(feature = "ml")]
        {
            let model = concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/models/mv1_group_a_farthest.onnx"
            );
            let model = crate::pipeline::model_resolver::ModelResolver::new(
                std::path::Path::new(model),
                &cfg,
            )
            .unwrap();
            resolvers.push(Box::new(model));
        }
        resolvers
    }

    #[test]
    fn every_edge_is_in_exactly_one_contig_for_every_resolver() {
        let mut joined = vec![false; all_resolvers("").len()];
        for genome in [genome_with_repeats()] {
            let graph = DeBruijnGraph::build(&tiled_reads(&genome), K).unwrap();
            let mut cut_count = 0;
            for (i, mut resolver) in all_resolvers(&genome).into_iter().enumerate() {
                let contigs = graph.traverse(&mut None, resolver.as_mut()).unwrap();
                let mut seen: HashSet<KmerKey> = HashSet::new();
                for c in &contigs {
                    for kmer in c.sequence.as_bytes().windows(K) {
                        // A branch taken by the resolver must not be walked
                        // again from the branching-node queue.
                        assert!(
                            seen.insert(KmerKey::encode(kmer)),
                            "{}: edge {} taken twice",
                            resolver.name(),
                            String::from_utf8_lossy(kmer)
                        );
                    }
                }
                assert_eq!(seen.len(), graph.edge_count(), "{}", resolver.name());
                if i == 0 {
                    cut_count = contigs.len();
                }
                joined[i] |= contigs.len() < cut_count;
            }
        }
        // Otherwise the check above would not cover a taken branch: cut
        // never joins, every other resolver (model included) does.
        assert!(!joined[0]);
        assert!(joined[1..].iter().all(|&j| j), "{joined:?}");
    }

    #[test]
    fn every_resolver_is_deterministic_across_graph_builds() {
        let genome = genome_with_repeats();
        let reads = tiled_reads(&genome);
        let run = |i: usize| -> Vec<String> {
            let graph = DeBruijnGraph::build(&reads, K).unwrap();
            let mut resolver = all_resolvers(&genome).remove(i);
            graph
                .traverse(&mut None, resolver.as_mut())
                .unwrap()
                .into_iter()
                .map(|c| c.sequence)
                .collect()
        };
        for i in 0..all_resolvers(&genome).len() {
            let first = run(i);
            for _ in 0..5 {
                assert_eq!(run(i), first, "resolver {i}");
            }
        }
    }

    #[test]
    fn contig_does_not_cross_a_base_outside_acgt() {
        // Two copies of a 40 bp repeat. In copy 2 the repeat is followed by
        // N, so the k-mer after the repeat is skipped and the repeat's last
        // node keeps only copy 1's continuation. Copy 2's source sorts first,
        // so its contig reaches the repeat before copy 1's.
        let mut rng = StdRng::seed_from_u64(11);
        let repeat = random_seq(&mut rng, 40);
        let copy1 = format!(
            "TTTTT{}A{repeat}{}",
            random_seq(&mut rng, 54),
            random_seq(&mut rng, 60)
        );
        let copy2 = format!(
            "AAAAA{}C{repeat}N{}",
            random_seq(&mut rng, 54),
            random_seq(&mut rng, 60)
        );
        let reads: Vec<DnaRead> = [&copy1, &copy2]
            .iter()
            .flat_map(|s| {
                [
                    DnaRead::new("r", s.to_string()),
                    DnaRead::new("r", s.to_string()),
                ]
            })
            .collect();
        let graph = DeBruijnGraph::build(&reads, K).unwrap();
        let repeat_end = &graph.nodes[&NodeId::encode(&repeat.as_bytes()[40 - (K - 1)..])];
        assert_eq!(repeat_end.out_degree, 1);
        assert!(repeat_end.unknown_successor);

        for mut resolver in all_resolvers(&copy1) {
            let contigs = graph.traverse(&mut None, resolver.as_mut()).unwrap();
            for c in &contigs {
                assert!(
                    copy1.contains(&c.sequence) || copy2.contains(&c.sequence),
                    "{}: contig crosses the N into the other copy: {}",
                    resolver.name(),
                    c.sequence
                );
            }
            let kmers: usize = contigs.iter().map(|c| c.edge_count).sum();
            assert_eq!(kmers, graph.edge_count(), "{}", resolver.name());
        }
    }
}
