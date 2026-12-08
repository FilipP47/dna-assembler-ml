//! `JunctionAnalyzer` - strategy interface for collecting branching-node data.
//!
//! The assembler calls `analyze` every time it reaches a branching node
//! (except nodes flagged `unknown_successor`).
//! Implementations decide what to record and how to store it.
//! `NoOpAnalyzer` is a do-nothing implementation with zero overhead; the CLI
//! itself passes no analyzer (`None`) when analysis is off.

use super::features::{JunctionContext, JunctionFeatures};
use crate::core::graph::DeBruijnGraph;
use anyhow::Result;
use std::path::Path;

/// Strategy interface for branching-node analysis.
pub trait JunctionAnalyzer {
    /// Called by the assembler each time it reaches a branching node.
    ///
    /// Implementations should compute features from `ctx` and store them;
    /// `graph` is the graph being traversed, for features that need more
    /// than `ctx` (e.g. branch sequences).
    fn analyze(&mut self, graph: &DeBruijnGraph, ctx: &JunctionContext) -> JunctionFeatures;

    /// Write all collected features to `path` (e.g. CSV).
    fn export(&self, path: &Path) -> Result<()>;

    /// Number of records collected so far: one per `analyze` call, i.e. per
    /// analyzed branching node (`MlDataCollector` stores each; the
    /// training-data generator also counts nodes dropped by the coverage
    /// filter). The assembler writes `junctions.csv` only when it is > 0.
    fn junction_count(&self) -> usize;

    /// Whether `export` writes a file. `false` for analyzers that write their
    /// output elsewhere during traversal (the training-data generator), so
    /// the assembler does not report a `junctions.csv` that is never created.
    fn exports_csv(&self) -> bool {
        true
    }
}

/// A zero-overhead placeholder used when `--analyze` is not passed.
///
/// Satisfies the type system without allocating anything.
pub struct NoOpAnalyzer;

impl JunctionAnalyzer for NoOpAnalyzer {
    fn analyze(&mut self, _graph: &DeBruijnGraph, ctx: &JunctionContext) -> JunctionFeatures {
        JunctionFeatures {
            depth_in_contig: ctx.depth_in_contig,
            out_degree: ctx.out_degree,
            in_degree: ctx.in_degree,
            ..Default::default()
        }
    }

    fn export(&self, _path: &Path) -> Result<()> {
        Ok(())
    }

    fn junction_count(&self) -> usize {
        0
    }
}
