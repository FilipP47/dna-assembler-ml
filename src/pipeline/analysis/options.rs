//! Fine-grained feature flags for the junction analysis module.
//!
//! Each flag controls whether a specific feature category is collected
//! when the assembler encounters a branching node. `MlDataCollector` acts
//! on `coverage` and `read_count` only; `sequence_context`, `local_graph`
//! and `local_graph_depth` are reserved: not yet populated by
//! `MlDataCollector`, so setting them has no effect.

/// Feature-flag set controlling what the junction analyzer records.
#[derive(Debug, Clone)]
pub struct AnalysisOptions {
    /// Per-branch edge coverage at the branching node and the ratio of the
    /// highest to the total (`cov_A`..`cov_T`, `cov_ratio` in `junctions.csv`).
    pub coverage: bool,

    /// Reserved: not yet populated by `MlDataCollector`; setting the flag has
    /// no effect.
    pub sequence_context: bool,

    /// Sum of the outgoing branch coverages, i.e. k-mer coverage, not a count
    /// of reads (`reads` in `junctions.csv`).
    pub read_count: bool,

    /// Reserved: not yet populated by `MlDataCollector`; setting the flag has
    /// no effect.
    pub local_graph: bool,

    /// Reserved for `local_graph`; currently unused.
    pub local_graph_depth: usize,
}

impl AnalysisOptions {
    /// Enable every feature with default depth.
    pub fn all() -> Self {
        Self {
            coverage: true,
            sequence_context: true,
            read_count: true,
            local_graph: true,
            local_graph_depth: 3,
        }
    }

    /// Disable everything - useful as a starting point for selective enabling.
    pub fn none() -> Self {
        Self {
            coverage: false,
            sequence_context: false,
            read_count: false,
            local_graph: false,
            local_graph_depth: 0,
        }
    }
}

impl Default for AnalysisOptions {
    fn default() -> Self {
        Self::all()
    }
}
