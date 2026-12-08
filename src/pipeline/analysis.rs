//! Junction analysis: feature extraction and ML data collection.
//!
//! "Junction" in the type names here (`JunctionAnalyzer`, `JunctionContext`,
//! `JunctionFeatures`) means a branching node (out-degree >= 2) where the
//! assembler calls the analyzer (except nodes flagged `unknown_successor`);
//! the training-data generator then keeps only the nodes with at least two
//! branches of coverage >= `min_branch_coverage` (junctions, REQ024).
pub mod collector;
pub mod features;
pub mod options;
pub mod traits;

pub use collector::MlDataCollector;
pub use features::{JunctionContext, JunctionFeatures};
pub use options::AnalysisOptions;
pub use traits::{JunctionAnalyzer, NoOpAnalyzer};
