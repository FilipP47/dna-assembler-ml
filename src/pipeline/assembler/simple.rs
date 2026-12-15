//! `SimpleAssembler`: contigs from `DeBruijnGraph::traverse`, written to
//! `contigs.fasta` (60 bases per line), with optional `junctions.csv`.

use anyhow::{Context, Result};
use std::{
    fs,
    io::{BufWriter, Write},
    path::Path,
};

use super::traits::Assembler;
use crate::core::contig::{Contig, ContigStats};
use crate::core::graph::DeBruijnGraph;
use crate::pipeline::analysis::JunctionAnalyzer;
use crate::pipeline::resolver::BranchResolver;

/// Assembler over `DeBruijnGraph::traverse`; at every branching node
/// (out-degree >= 2) a `BranchResolver` decides whether the contig continues
/// along one branch or is cut.
pub struct SimpleAssembler;

impl Assembler for SimpleAssembler {
    fn name(&self) -> &'static str {
        "SimpleAssembler (greedy, resolver at junctions)"
    }

    fn assemble(
        &self,
        graph: &DeBruijnGraph,
        analyzer: &mut Option<Box<dyn JunctionAnalyzer>>,
        resolver: &mut dyn BranchResolver,
    ) -> Result<Vec<Contig>> {
        graph.print_stats();
        println!("Branch resolver: {}", resolver.name());
        let contigs = graph.traverse(analyzer, resolver)?;
        resolver.finish()?;
        if let Some(summary) = resolver.summary() {
            println!("{summary}");
        }
        Ok(contigs)
    }
}

impl SimpleAssembler {
    /// Assemble contigs, write them to `output_dir/contigs.fasta`, and optionally
    /// export the analyzer's records to `output_dir/junctions.csv` (only for
    /// analyzers whose `exports_csv` is true, i.e. `--analyze`).
    pub fn run(
        &self,
        graph: &DeBruijnGraph,
        output_dir: &Path,
        analyzer: &mut Option<Box<dyn JunctionAnalyzer>>,
        resolver: &mut dyn BranchResolver,
    ) -> Result<Vec<Contig>> {
        let contigs = self.assemble(graph, analyzer, resolver)?;

        fs::create_dir_all(output_dir)
            .with_context(|| format!("Cannot create: {}", output_dir.display()))?;

        let fasta_path = output_dir.join("contigs.fasta");
        let file = fs::File::create(&fasta_path)?;
        let mut w = BufWriter::new(file);
        for c in &contigs {
            write!(w, "{}", c.to_fasta_record(60))?;
        }
        println!("Contigs written -> {}", fasta_path.display());

        if let Some(ref a) = analyzer {
            if !a.exports_csv() {
                println!("Branching nodes analyzed: {}", a.junction_count());
            } else if a.junction_count() > 0 {
                let csv = output_dir.join("junctions.csv");
                a.export(&csv)?;
                println!("Junctions ({}) -> {}", a.junction_count(), csv.display());
            }
        }

        ContigStats::compute(&contigs).print();
        Ok(contigs)
    }
}
