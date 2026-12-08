//! Data structures describing a single branching node in the de Bruijn graph.
//!
//! `JunctionContext`  - everything the assembler knows at the moment it reaches
//!                      a branching node.  Passed to `JunctionAnalyzer::analyze`.
//!
//! `JunctionFeatures` - the computed feature vector ready for ML export.
//!                      Fields are `Option<...>` so the collector can populate
//!                      only those enabled by `AnalysisOptions`.

use crate::core::kmer::NodeId;

/// Snapshot of the assembler state at a branching node.
///
/// The analyzer receives this and extracts whatever features it needs.
#[derive(Debug, Clone)]
pub struct JunctionContext {
    /// Encoded ID of the branching node ((k-1)-mer).
    pub node_id: NodeId,

    /// Number of edges (kmers) traversed so far in the current contig.
    pub depth_in_contig: usize,

    /// Number of outgoing edges from this node (always >= 2 at a branching node).
    pub out_degree: u8,

    /// Number of incoming edges into this node.
    pub in_degree: u8,

    /// Per-branch coverage: `branch_coverage[i]` is the coverage of
    /// the edge at `out_edges[i]`, or `None` if that slot is empty.
    pub branch_coverage: [Option<u32>; 4],

    /// Contig sequence up to and including the branching node.
    pub context_seq: String,

    /// `Contig::id` of the contig that reached the branching node.
    pub contig_id: usize,
}

impl JunctionContext {
    /// Construct a branching-node context from all assembler-side fields.
    pub fn new(
        node_id: NodeId,
        depth_in_contig: usize,
        out_degree: u8,
        in_degree: u8,
        branch_coverage: [Option<u32>; 4],
        context_seq: String,
        contig_id: usize,
    ) -> Self {
        Self {
            node_id,
            depth_in_contig,
            out_degree,
            in_degree,
            branch_coverage,
            context_seq,
            contig_id,
        }
    }
}

/// Feature vector for one analyzed branching node (one row of `junctions.csv`).
///
/// Optional fields are `Option<>` so absent features are explicit, not
/// zero-filled. `MlDataCollector` fills the degrees, `depth_in_contig`,
/// `branch_coverage`, `coverage_ratio_max` and `total_read_count`;
/// `node_sequence`, `local_node_count` and `local_junction_count` are
/// reserved and always `None`.
#[derive(Debug, Clone, Default)]
pub struct JunctionFeatures {
    /// Coverage of each outgoing branch (indices 0-3 -> A/C/G/T).
    pub branch_coverage: Option<[Option<u32>; 4]>,

    /// Ratio of max-branch to total coverage at this branching node.
    pub coverage_ratio_max: Option<f64>,

    /// Reserved: not yet populated by `MlDataCollector` (always `None`).
    pub node_sequence: Option<String>,

    /// Sum of the coverage of the outgoing branches (`branch_coverage`),
    /// i.e. k-mer coverage, not a count of reads.
    pub total_read_count: Option<u32>,

    /// Reserved: not yet populated by `MlDataCollector` (always `None`).
    pub local_node_count: Option<usize>,

    /// Reserved: not yet populated by `MlDataCollector` (always `None`).
    pub local_junction_count: Option<usize>,

    /// Number of edges (k-mers) traversed in the current contig before this
    /// branching node; counts edges, not bases.
    pub depth_in_contig: usize,

    /// Out-degree of the branching node.
    pub out_degree: u8,

    /// In-degree of the branching node.
    pub in_degree: u8,
}
