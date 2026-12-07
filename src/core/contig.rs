//! Assembled contigs and their summary statistics (count, lengths, N50,
//! mean coverage).

/// A single assembled contig produced by graph traversal.
#[derive(Debug, Clone)]
pub struct Contig {
    /// 0-based index in traversal order; written as `contig_<id>` in FASTA.
    pub id: usize,
    /// Bases of the contig: the start (k-1)-mer plus one base per edge.
    pub sequence: String,
    /// Length of `sequence` in bases.
    pub length: usize,
    /// Mean coverage of the edges (k-mers) the contig walked.
    pub avg_coverage: f64,
    /// Number of edges (k-mers) the contig walked.
    pub edge_count: usize,
}

impl Contig {
    /// Construct a contig, computing `length` from the sequence automatically.
    pub fn new(id: usize, sequence: String, avg_coverage: f64, edge_count: usize) -> Self {
        let length = sequence.len();
        Self {
            id,
            sequence,
            length,
            avg_coverage,
            edge_count,
        }
    }

    /// Format this contig as a FASTA record with sequence lines wrapped at `line_width`.
    pub fn to_fasta_record(&self, line_width: usize) -> String {
        let mut s = format!(
            ">contig_{} len={} avg_cov={:.2} edges={}\n",
            self.id, self.length, self.avg_coverage, self.edge_count
        );
        for chunk in self.sequence.as_bytes().chunks(line_width) {
            s.push_str(std::str::from_utf8(chunk).unwrap());
            s.push('\n');
        }
        s
    }
}

/// Summary statistics over a collection of contigs.
///
/// ```
/// use dna_assembler::core::contig::{Contig, ContigStats};
///
/// let contigs: Vec<Contig> = [50, 30, 20]
///     .iter()
///     .enumerate()
///     .map(|(i, &len)| Contig::new(i, "A".repeat(len), 10.0, len - 20))
///     .collect();
/// let stats = ContigStats::compute(&contigs);
/// // Lengths sorted descending: 50 alone reaches half of 100 bp.
/// assert_eq!(stats.n50, 50);
/// assert_eq!((stats.count, stats.total_length), (3, 100));
/// assert_eq!((stats.min_length, stats.max_length), (20, 50));
/// ```
#[derive(Debug)]
pub struct ContigStats {
    /// Number of contigs.
    pub count: usize,
    /// Sum of contig lengths in bases.
    pub total_length: usize,
    /// Length of the shortest contig (0 for no contigs).
    pub min_length: usize,
    /// Length of the longest contig (0 for no contigs).
    pub max_length: usize,
    /// Length of the contig at which the running sum of lengths, sorted
    /// descending, first reaches `total_length / 2` (integer division).
    pub n50: usize,
    /// Unweighted mean of `Contig::avg_coverage` over all contigs.
    pub mean_coverage: f64,
}

impl ContigStats {
    /// Compute summary statistics from a slice of contigs.
    pub fn compute(contigs: &[Contig]) -> Self {
        if contigs.is_empty() {
            return Self {
                count: 0,
                total_length: 0,
                min_length: 0,
                max_length: 0,
                n50: 0,
                mean_coverage: 0.0,
            };
        }
        let count = contigs.len();
        let total_length = contigs.iter().map(|c| c.length).sum();
        let min_length = contigs.iter().map(|c| c.length).min().unwrap();
        let max_length = contigs.iter().map(|c| c.length).max().unwrap();
        let mean_coverage = contigs.iter().map(|c| c.avg_coverage).sum::<f64>() / count as f64;

        let mut lengths: Vec<usize> = contigs.iter().map(|c| c.length).collect();
        lengths.sort_unstable_by(|a, b| b.cmp(a));
        let half = total_length / 2;
        let mut cum = 0;
        let mut n50 = 0;
        for l in &lengths {
            cum += l;
            if cum >= half {
                n50 = *l;
                break;
            }
        }
        Self {
            count,
            total_length,
            min_length,
            max_length,
            n50,
            mean_coverage,
        }
    }

    /// Print a human-readable summary to stdout.
    pub fn print(&self) {
        println!("Contig stats:");
        println!("  Count        = {}", self.count);
        println!("  Total length = {} bp", self.total_length);
        println!(
            "  Min / Max    = {} / {} bp",
            self.min_length, self.max_length
        );
        println!("  N50          = {} bp", self.n50);
        println!("  Mean cov     = {:.2}x", self.mean_coverage);
    }
}
