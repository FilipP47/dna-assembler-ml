//! The `Assembler` trait: turns a de Bruijn graph into contigs.

use crate::core::contig::Contig;
use crate::core::graph::DeBruijnGraph;
use crate::pipeline::analysis::JunctionAnalyzer;
use crate::pipeline::resolver::BranchResolver;
use anyhow::Result;

/// Strategy interface for a DNA assembler.
pub trait Assembler {
    /// Traverse `graph` and return the assembled contigs.
    ///
    /// `analyzer` receives a callback at every branching node (except those
    /// flagged `unknown_successor`) if `Some`;
    /// `resolver` then decides whether the contig continues or is cut.
    fn assemble(
        &self,
        graph: &DeBruijnGraph,
        analyzer: &mut Option<Box<dyn JunctionAnalyzer>>,
        resolver: &mut dyn BranchResolver,
    ) -> Result<Vec<Contig>>;

    /// Human-readable name of this assembler strategy.
    fn name(&self) -> &'static str;
}
