//! High-level pipeline components: assembler, simulator, analysis.
pub mod analysis;
pub mod assembler;
pub mod decision_log;
pub mod junction_features;
#[cfg(feature = "ml")]
pub mod model_resolver;
pub mod resolver;
pub mod simulator;
pub mod training_data;
