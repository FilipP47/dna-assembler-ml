//! De novo DNA assembler on a de Bruijn graph, with an optional CNN branch
//! resolver at branching nodes (out-degree >= 2).
//!
//! The `dna-assembler` binary (`src/main.rs`) simulates reads from a
//! reference, builds the graph, walks it into contigs and can write one
//! training row per junction for the Python model in `ml/`.
//!
//! # Modules
//!
//! - [`core`]: 2-bit k-mer encoding ([`core::kmer::encoding::DnaKey`]), the
//!   de Bruijn graph and its traversal ([`DeBruijnGraph`]), contigs and N50.
//! - [`pipeline`]: read simulator, assembler, branch resolvers at nodes with
//!   out-degree >= 2 ([`CutResolver`], [`MaxCoverageResolver`],
//!   [`OracleResolver`]), their decision log ([`DecisionLog`]), junction
//!   analysis and the training data generator.
//! - [`infra`]: simulator and assembler configuration, FASTA input and output.
//!
//! # Feature `ml`
//!
//! Off by default. It adds the `tract-onnx` dependency and
//! `pipeline::model_resolver` (`ModelScorer`, `ModelResolver`, `ModelStats`),
//! which scores branches with an ONNX model exported by `ml/main.py export`
//! (`--resolver model`).
//!
//! # Example
//!
//! Two reads share the prefix `ACGTT` and then differ, so node `GTT` has
//! out-degree 2. [`CutResolver`] cuts there, and each branch starts at the
//! branching node:
//!
//! ```
//! use dna_assembler::infra::io::DnaRead;
//! use dna_assembler::{CutResolver, DeBruijnGraph};
//!
//! let reads = vec![
//!     DnaRead::new("r1", "ACGTTGCA"),
//!     DnaRead::new("r2", "ACGTTCCA"),
//! ];
//! let graph = DeBruijnGraph::build(&reads, 4)?;
//! let mut contigs: Vec<String> = graph
//!     .traverse(&mut None, &mut CutResolver)?
//!     .into_iter()
//!     .map(|c| c.sequence)
//!     .collect();
//! contigs.sort();
//! assert_eq!(contigs, ["ACGTT", "GTTCCA", "GTTGCA"]);
//! # Ok::<(), anyhow::Error>(())
//! ```
#![warn(missing_docs)]
pub mod core;
pub mod infra;
pub mod pipeline;

pub use core::graph::DeBruijnGraph;
pub use infra::config::{AssemblerConfig, SimulatorConfig};
pub use infra::io::{
    join_records, reader_for_path, FastaReader, FastaWriter, ReadParser, ReadWriter,
};
pub use pipeline::analysis::traits::JunctionAnalyzer;
pub use pipeline::analysis::{AnalysisOptions, MlDataCollector};
pub use pipeline::assembler::SimpleAssembler;
pub use pipeline::decision_log::DecisionLog;
#[cfg(feature = "ml")]
pub use pipeline::model_resolver::{ModelResolver, ModelScorer, ModelStats};
pub use pipeline::resolver::{
    context_inside_repeat, BranchResolver, CutInsideRepeat, CutResolver, MaxCoverageResolver,
    OracleResolver, OracleStats,
};
pub use pipeline::simulator::{RandomReadSimulator, ReadSimulator};
pub use pipeline::training_data::{GeneratorStats, TrainingDataConfig, TrainingDataGenerator};
