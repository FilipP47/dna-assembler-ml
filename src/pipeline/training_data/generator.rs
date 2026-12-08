//! Training-data generator: writes a CSV during graph traversal.
//!
//! The assembler calls the generator at every branching node it reaches. A
//! row is written only for junctions (REQ024): branching nodes with at least
//! two branches of coverage >= `min_branch_coverage`. Each row contains:
//!   - Context (the last `context_len` nucleotides of the contig, ending with
//!     the junction's (k-1)-mer)
//!   - Sequences and coverages of the branches that pass the coverage filter
//!   - Ground truth (the correct branch according to the reference genome)
//!   - Aggregate coverage statistics (cov_ratio, total_reads)

use anyhow::{Context, Result};
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

use super::ground_truth::{find_ground_truth, GroundTruth};
use crate::{
    core::graph::DeBruijnGraph,
    core::kmer::{NodeId, INDEX_TO_BASE},
    pipeline::junction_features::{covered_branches, upstream_repeat_len, CoverageSummary},
};

/// Parameters controlling what context and branch data are captured per junction.
#[derive(Debug, Clone)]
pub struct TrainingDataConfig {
    /// Number of nucleotides of context captured before the junction.
    pub context_len: usize,
    /// Number of nucleotides sampled along each branch after the junction.
    pub branch_len: usize,
    /// Minimum branch coverage - branches below this threshold are skipped as likely noise.
    pub min_branch_coverage: u32,
}

impl Default for TrainingDataConfig {
    fn default() -> Self {
        Self {
            context_len: 100,
            branch_len: 100,
            min_branch_coverage: 2,
        }
    }
}

/// Streams training data to a CSV file during graph traversal.
///
/// Implements `JunctionAnalyzer` so it plugs directly into the assembler pipeline.
pub struct TrainingDataGenerator {
    cfg: TrainingDataConfig,
    reference: String,
    writer: BufWriter<File>,
    stats: GeneratorStats,
    k: usize,
}

/// Counters accumulated while generating training data.
#[derive(Debug, Default)]
pub struct GeneratorStats {
    /// Calls to `analyze`, including branching nodes dropped by the coverage
    /// filter; also the source of `junction_id` (so ids may have gaps).
    pub total_branching_nodes: usize,
    /// Written rows labeled `Known`.
    pub labeled: usize,
    /// Written rows labeled `Ambiguous`.
    pub ambiguous: usize,
    /// Written rows labeled `NotFound`.
    pub not_found: usize,
    /// Branches below `min_branch_coverage`, summed over all analyzed
    /// branching nodes.
    pub skipped_low_cov: usize,
}

impl GeneratorStats {
    /// Print a human-readable summary to stdout.
    pub fn print(&self) {
        println!("Training data stats:");
        println!("  Branching nodes:   {}", self.total_branching_nodes);
        println!("  Labeled (usable):  {}", self.labeled);
        println!("  Ambiguous:         {}", self.ambiguous);
        println!("  Not in reference:  {}", self.not_found);
        println!("  Low cov (skipped): {}", self.skipped_low_cov);
        if self.total_branching_nodes > 0 {
            println!(
                "  Label rate:        {:.1}%",
                self.labeled as f64 / self.total_branching_nodes as f64 * 100.0
            );
        }
    }
}

impl TrainingDataGenerator {
    /// Create a new generator, writing the CSV header to `output_path`.
    ///
    /// # Arguments
    /// - `cfg` - feature-extraction parameters
    /// - `reference` - full reference genome string (used for ground-truth lookup)
    /// - `output_path` - CSV destination; parent directories are created if needed
    /// - `graph` - the de Bruijn graph; only its `k` is stored, the graph itself is
    ///   passed to every `analyze` call
    pub fn new(
        cfg: TrainingDataConfig,
        reference: String,
        output_path: &Path,
        graph: &DeBruijnGraph,
    ) -> Result<Self> {
        if let Some(parent) = output_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }

        let file = File::create(output_path)
            .with_context(|| format!("Cannot create training CSV: {}", output_path.display()))?;
        let mut writer = BufWriter::new(file);

        writeln!(
            writer,
            "junction_id,contig_id,depth_in_contig,out_degree,in_degree,\
             node_seq,context_seq,\
             branch_A_seq,branch_A_cov,\
             branch_C_seq,branch_C_cov,\
             branch_G_seq,branch_G_cov,\
             branch_T_seq,branch_T_cov,\
             ground_truth,gt_ambiguous,\
             cov_ratio_max,total_reads,k,repeat_len"
        )?;

        Ok(Self {
            cfg,
            reference,
            writer,
            stats: GeneratorStats::default(),
            k: graph.k,
        })
    }

    #[allow(clippy::too_many_arguments)]
    /// Record one branching node reached during traversal and write its CSV
    /// row when it is a junction (REQ024).
    ///
    /// # Arguments
    /// - `graph` - the de Bruijn graph (for branch-sequence extraction)
    /// - `node_id` - branching node identifier
    /// - `context_seq` - contig sequence assembled so far
    /// - `contig_id` - index of the current contig
    /// - `depth` - number of edges traversed in this contig before the node
    /// - `out_degree` - number of outgoing edges at the node
    /// - `in_degree` - number of incoming edges at the node
    pub fn record_junction(
        &mut self,
        graph: &DeBruijnGraph,
        node_id: &NodeId,
        context_seq: &str,
        contig_id: usize,
        depth: usize,
        out_degree: u8,
        in_degree: u8,
    ) -> Result<()> {
        self.stats.total_branching_nodes += 1;

        let node = match graph.nodes.get(node_id) {
            Some(n) => n,
            None => return Ok(()),
        };

        let node_seq = node_id.decode();

        let covered = covered_branches(
            graph,
            node,
            self.cfg.min_branch_coverage,
            self.cfg.branch_len,
        );
        self.stats.skipped_low_cov += covered.skipped_low_cov;
        if covered.branches.len() < 2 {
            return Ok(());
        }

        let mut branch_seq: [Option<String>; 4] = [None, None, None, None];
        let mut branch_cov: [Option<u32>; 4] = [None, None, None, None];
        let mut available_branches: Vec<u8> = Vec::new();
        for b in &covered.branches {
            branch_seq[b.base_idx] = Some(b.sequence.clone());
            branch_cov[b.base_idx] = Some(b.coverage);
            available_branches.push(INDEX_TO_BASE[b.base_idx] as u8);
        }

        let ctx = if context_seq.len() > self.cfg.context_len {
            &context_seq[context_seq.len() - self.cfg.context_len..]
        } else {
            context_seq
        };

        let ground_truth = find_ground_truth(ctx, &self.reference, &available_branches);

        match &ground_truth {
            GroundTruth::Known { .. } => self.stats.labeled += 1,
            GroundTruth::Ambiguous => self.stats.ambiguous += 1,
            GroundTruth::NotFound => self.stats.not_found += 1,
        }

        let CoverageSummary {
            total_reads,
            cov_ratio_max,
        } = CoverageSummary::from_branches(&covered.branches);

        let branch_fields: String = (0..4)
            .flat_map(|i| {
                let seq = branch_seq[i].as_deref().unwrap_or("NA").to_string();
                let cov = branch_cov[i]
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "NA".into());
                [seq, cov]
            })
            .collect::<Vec<_>>()
            .join(",");

        let (gt, gt_amb) = ground_truth.to_csv_value();

        let repeat_len = upstream_repeat_len(graph, node_id);

        let row = format!(
            "{},{},{},{},{},{},{},{},{},{},{:.4},{},{},{}",
            self.stats.total_branching_nodes - 1,
            contig_id,
            depth,
            out_degree,
            in_degree,
            node_seq,
            ctx,
            branch_fields,
            gt,
            gt_amb,
            cov_ratio_max,
            total_reads,
            self.k,
            repeat_len,
        );
        writeln!(self.writer, "{}", row)?;
        Ok(())
    }

    /// Flush the writer and return the accumulated statistics.
    pub fn finish(mut self) -> Result<GeneratorStats> {
        self.writer.flush()?;
        Ok(self.stats)
    }
}

impl crate::pipeline::analysis::JunctionAnalyzer for TrainingDataGenerator {
    fn analyze(
        &mut self,
        graph: &DeBruijnGraph,
        ctx: &crate::pipeline::analysis::JunctionContext,
    ) -> crate::pipeline::analysis::JunctionFeatures {
        let _ = self.record_junction(
            graph,
            &ctx.node_id,
            &ctx.context_seq,
            ctx.contig_id,
            ctx.depth_in_contig,
            ctx.out_degree,
            ctx.in_degree,
        );

        // Return an empty feature object; the generator writes directly to CSV.
        crate::pipeline::analysis::JunctionFeatures::default()
    }

    fn export(&self, _path: &std::path::Path) -> Result<()> {
        // The BufWriter is flushed incrementally; nothing extra to do on export.
        Ok(())
    }

    fn junction_count(&self) -> usize {
        self.stats.total_branching_nodes
    }

    fn exports_csv(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    //! Small hand-built graphs for REQ024 (branch coverage filter) and REQ025
    //! (context and branch windows).
    use super::*;
    use crate::infra::io::DnaRead;
    use crate::pipeline::analysis::JunctionAnalyzer;
    use rand::{rngs::StdRng, Rng, SeedableRng};
    use std::collections::HashMap;

    const K: usize = 21;

    /// Random ACGT string; seeded so every run builds the same graph.
    fn random_seq(rng: &mut StdRng, len: usize) -> String {
        (0..len)
            .map(|_| INDEX_TO_BASE[rng.gen_range(0..4)])
            .collect()
    }

    /// Random tail of `len` bases whose first base is `first`.
    fn branch(rng: &mut StdRng, first: char, len: usize) -> String {
        format!("{first}{}", random_seq(rng, len - 1))
    }

    /// Build a graph from `(sequence, copies)`; each copy adds 1 to every k-mer's coverage.
    fn graph_from(reads: &[(String, usize)]) -> DeBruijnGraph {
        let reads: Vec<DnaRead> = reads
            .iter()
            .flat_map(|(seq, copies)| (0..*copies).map(move |_| DnaRead::new("r", seq.clone())))
            .collect();
        DeBruijnGraph::build(&reads, K).unwrap()
    }

    /// Node id of the last (k-1) bases of `seq`.
    fn node_of(seq: &str) -> NodeId {
        NodeId::encode(&seq.as_bytes()[seq.len() - (K - 1)..])
    }

    /// Parse the CSV written by the generator into header-keyed rows.
    fn read_rows(path: &Path) -> Vec<HashMap<String, String>> {
        let text = std::fs::read_to_string(path).unwrap();
        let mut lines = text.lines();
        let header: Vec<&str> = lines.next().unwrap().split(',').collect();
        lines
            .map(|line| {
                header
                    .iter()
                    .zip(line.split(','))
                    .map(|(h, v)| (h.to_string(), v.to_string()))
                    .collect()
            })
            .collect()
    }

    /// Record the junction at the end of `prefix` and return the written rows.
    fn record_at(graph: &DeBruijnGraph, prefix: &str, dir: &Path) -> Vec<HashMap<String, String>> {
        let path = dir.join("train.csv");
        let mut gen =
            TrainingDataGenerator::new(TrainingDataConfig::default(), prefix.into(), &path, graph)
                .unwrap();
        let node = node_of(prefix);
        let n = &graph.nodes[&node];
        gen.record_junction(graph, &node, prefix, 0, 0, n.out_degree, n.in_degree)
            .unwrap();
        gen.finish().unwrap();
        read_rows(&path)
    }

    #[test]
    fn default_config_matches_requirements() {
        let cfg = TrainingDataConfig::default();
        assert_eq!(
            (cfg.context_len, cfg.branch_len, cfg.min_branch_coverage),
            (100, 100, 2)
        );
    }

    #[test]
    fn branch_below_min_coverage_is_na() {
        let mut rng = StdRng::seed_from_u64(1);
        let prefix = random_seq(&mut rng, 60);
        let graph = graph_from(&[
            (prefix.clone() + &branch(&mut rng, 'A', 40), 3),
            (prefix.clone() + &branch(&mut rng, 'C', 40), 2),
            (prefix.clone() + &branch(&mut rng, 'G', 40), 1),
        ]);
        assert_eq!(graph.nodes[&node_of(&prefix)].out_degree, 3);
        let dir = tempfile::tempdir().unwrap();

        let rows = record_at(&graph, &prefix, dir.path());

        assert_eq!(rows.len(), 1);
        let row = &rows[0];
        assert_eq!(row["branch_A_cov"], "3");
        assert_eq!(row["branch_C_cov"], "2");
        assert_eq!(row["branch_G_seq"], "NA");
        assert_eq!(row["branch_G_cov"], "NA");
        assert_eq!(row["branch_T_seq"], "NA");
        assert_eq!(row["out_degree"], "3");
    }

    #[test]
    fn junction_with_fewer_than_two_covered_branches_is_not_written() {
        let mut rng = StdRng::seed_from_u64(2);
        let prefix = random_seq(&mut rng, 60);
        let graph = graph_from(&[
            (prefix.clone() + &branch(&mut rng, 'A', 40), 2),
            (prefix.clone() + &branch(&mut rng, 'T', 40), 1),
        ]);
        assert_eq!(graph.nodes[&node_of(&prefix)].out_degree, 2);
        let dir = tempfile::tempdir().unwrap();

        let rows = record_at(&graph, &prefix, dir.path());

        assert!(rows.is_empty(), "expected header only, got {rows:?}");
    }

    #[test]
    fn context_is_last_100_nt_including_junction_node() {
        let mut rng = StdRng::seed_from_u64(3);
        let prefix = random_seq(&mut rng, 150);
        let long_branch = branch(&mut rng, 'A', 130);
        let short_branch = branch(&mut rng, 'C', 40);
        let graph = graph_from(&[
            (prefix.clone() + &long_branch, 2),
            (prefix.clone() + &short_branch, 2),
        ]);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("train.csv");
        let gen = TrainingDataGenerator::new(
            TrainingDataConfig::default(),
            prefix.clone(),
            &path,
            &graph,
        )
        .unwrap();
        let mut analyzer: Option<Box<dyn JunctionAnalyzer>> = Some(Box::new(gen));

        // Full traversal, so the context comes from the assembler's contig.
        graph
            .traverse(&mut analyzer, &mut crate::pipeline::resolver::CutResolver)
            .unwrap();
        drop(analyzer); // flushes the BufWriter

        let rows = read_rows(&path);
        assert_eq!(rows.len(), 1);
        let row = &rows[0];
        assert_eq!(row["context_seq"], prefix[prefix.len() - 100..]);
        assert!(row["context_seq"].ends_with(&row["node_seq"]));
        assert_eq!(row["node_seq"], prefix[prefix.len() - (K - 1)..]);
        // Long branch is cut at branch_len = 100, the short one ends at its dead end.
        assert_eq!(row["branch_A_seq"], long_branch[..100]);
        assert_eq!(row["branch_C_seq"], short_branch);
    }

    #[test]
    fn short_context_is_kept_whole() {
        let mut rng = StdRng::seed_from_u64(4);
        let prefix = random_seq(&mut rng, 60);
        let graph = graph_from(&[
            (prefix.clone() + &branch(&mut rng, 'G', 30), 2),
            (prefix.clone() + &branch(&mut rng, 'T', 30), 2),
        ]);
        let dir = tempfile::tempdir().unwrap();

        let rows = record_at(&graph, &prefix, dir.path());

        assert_eq!(rows[0]["context_seq"], prefix);
    }

    #[test]
    fn branch_stops_at_downstream_junction() {
        let mut rng = StdRng::seed_from_u64(5);
        let prefix = random_seq(&mut rng, 60);
        let a_branch = branch(&mut rng, 'A', 130);
        // A second read leaves a_branch after 30 bases, so the node there has out_degree 2.
        let fork_base = if a_branch.as_bytes()[30] == b'G' {
            'T'
        } else {
            'G'
        };
        let fork = format!("{}{}", &a_branch[..30], branch(&mut rng, fork_base, 40));
        let graph = graph_from(&[
            (prefix.clone() + &a_branch, 2),
            (prefix.clone() + &fork, 2),
            (prefix.clone() + &branch(&mut rng, 'C', 40), 2),
        ]);
        let downstream = node_of(&(prefix.clone() + &a_branch[..30]));
        assert_eq!(graph.nodes[&downstream].out_degree, 2);
        let dir = tempfile::tempdir().unwrap();

        let rows = record_at(&graph, &prefix, dir.path());

        assert_eq!(rows[0]["branch_A_seq"], a_branch[..30]);
    }
}
