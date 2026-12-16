//! Decision log of `--resolver model` and `oracle` (`--decision-log`, REQ055).
//!
//! One TSV row per decision at a junction (at least two candidates after the
//! coverage filter): candidates, model scores and margin (`NA` for the
//! oracle), choice (`-` for a cut) and the `find_ground_truth` label of the
//! same context window, written as the `ground_truth` column of the training
//! CSV. With `--cut-inside-repeat` a decision cut by the repeat rule is also a
//! row, with `NA` scores and margin and `repeat` as the choice (REQ056). The
//! log never changes a choice.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use super::training_data::{find_ground_truth, GroundTruth};
use crate::core::kmer::NodeId;

/// Header row of the TSV.
pub const DECISION_LOG_HEADER: &str =
    "resolver\tnode_seq\tcontig_len\tctx_len\tn_cand\tcands\tscores\tmargin\tchosen\tlabel\tctx_seq";

/// One decision as the resolver saw it.
pub struct Decision<'a> {
    /// Short resolver name (`model`, `oracle`).
    pub resolver: &'a str,
    /// The branching node.
    pub node_id: &'a NodeId,
    /// Length of the contig assembled up to the node.
    pub contig_len: usize,
    /// The context window passed to the resolver (last `context_len` bases).
    pub context: &'a str,
    /// ASCII bases of the candidates, in order A, C, G, T.
    pub candidates: &'a [u8],
    /// Model scores parallel to `candidates`; empty for resolvers without scores.
    pub scores: &'a [f32],
    /// Best minus second best score; `None` without scores.
    pub margin: Option<f32>,
    /// ASCII base of the chosen branch, `None` for a cut.
    pub chosen: Option<u8>,
}

/// TSV writer with label counters.
pub struct DecisionLog {
    path: PathBuf,
    out: BufWriter<File>,
    reference: String,
    rows: usize,
    known: usize,
    chosen_is_label: usize,
    ambiguous: usize,
    not_found: usize,
    repeat_cuts: Option<[usize; 3]>,
}

impl DecisionLog {
    /// Create the TSV at `path` (overwriting it) and write the header;
    /// labels are searched in `reference`.
    ///
    /// # Errors
    /// The file cannot be created or written.
    pub fn create(path: &Path, reference: String) -> Result<Self> {
        let file = File::create(path)
            .with_context(|| format!("Cannot create decision log: {}", path.display()))?;
        let mut out = BufWriter::new(file);
        writeln!(out, "{DECISION_LOG_HEADER}")?;
        Ok(Self {
            path: path.to_path_buf(),
            out,
            reference,
            rows: 0,
            known: 0,
            chosen_is_label: 0,
            ambiguous: 0,
            not_found: 0,
            repeat_cuts: None,
        })
    }

    /// Label of `context` against the reference among `candidates`.
    pub fn label(&self, context: &str, candidates: &[u8]) -> GroundTruth {
        find_ground_truth(context, &self.reference, candidates)
    }

    /// Count rows cut by the repeat rule and report them in `summary`.
    pub fn track_cut_inside_repeat(&mut self) {
        self.repeat_cuts.get_or_insert([0; 3]);
    }

    /// Labels Known, Ambiguous, NotFound of rows cut by the repeat rule;
    /// `None` without `track_cut_inside_repeat`.
    pub fn repeat_cuts(&self) -> Option<[usize; 3]> {
        self.repeat_cuts
    }

    /// Write one row for `decision` with its `label`.
    ///
    /// # Errors
    /// The row cannot be written.
    pub fn record(&mut self, decision: &Decision, label: &GroundTruth) -> Result<()> {
        let chosen = decision
            .chosen
            .map_or_else(|| "-".to_string(), |b| char::from(b).to_string());
        self.write_row(decision, label, &chosen)
    }

    /// Write one row for a decision cut by the repeat rule before the
    /// resolver saw it: choice `repeat`; `decision.chosen` is ignored.
    ///
    /// # Errors
    /// The row cannot be written.
    pub fn record_cut_inside_repeat(
        &mut self,
        decision: &Decision,
        label: &GroundTruth,
    ) -> Result<()> {
        let counts = self.repeat_cuts.get_or_insert([0; 3]);
        counts[match label {
            GroundTruth::Known { .. } => 0,
            GroundTruth::Ambiguous => 1,
            GroundTruth::NotFound => 2,
        }] += 1;
        self.write_row(decision, label, "repeat")
    }

    fn write_row(&mut self, decision: &Decision, label: &GroundTruth, chosen: &str) -> Result<()> {
        match label {
            GroundTruth::Known { base, .. } => {
                self.known += 1;
                if decision.chosen == Some(*base) {
                    self.chosen_is_label += 1;
                }
            }
            GroundTruth::Ambiguous => self.ambiguous += 1,
            GroundTruth::NotFound => self.not_found += 1,
        }
        self.rows += 1;
        let scores = if decision.scores.is_empty() {
            "NA".to_string()
        } else {
            let s: Vec<String> = decision.scores.iter().map(|s| format!("{s:.4}")).collect();
            s.join(",")
        };
        let margin = decision
            .margin
            .map_or_else(|| "NA".to_string(), |m| format!("{m:.4}"));
        writeln!(
            self.out,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            decision.resolver,
            decision.node_id.decode(),
            decision.contig_len,
            decision.context.len(),
            decision.candidates.len(),
            String::from_utf8_lossy(decision.candidates),
            scores,
            margin,
            chosen,
            label.to_csv_value().0,
            decision.context
        )?;
        Ok(())
    }

    /// Flush the TSV.
    ///
    /// # Errors
    /// The buffered rows cannot be written.
    pub fn finish(&mut self) -> Result<()> {
        self.out
            .flush()
            .with_context(|| format!("Cannot write decision log: {}", self.path.display()))
    }

    /// One-line summary: rows, path, label counts, on `Known` rows how often
    /// the choice equals the label and, with `track_cut_inside_repeat`, the
    /// labels of the rows cut by the repeat rule.
    pub fn summary(&self) -> String {
        let repeat = self.repeat_cuts.map_or_else(String::new, |[k, a, n]| {
            format!(
                "; cut inside repeat {}: Known {k}, Ambiguous {a}, NotFound {n}",
                k + a + n
            )
        });
        format!(
            "Decision log: {} rows -> {} (label Known {}, chosen = label {}; Ambiguous {}; NotFound {}{repeat})",
            self.rows,
            self.path.display(),
            self.known,
            self.chosen_is_label,
            self.ambiguous,
            self.not_found
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decision<'a>(
        node: &'a NodeId,
        ctx: &'a str,
        cands: &'a [u8],
        scores: &'a [f32],
        chosen: Option<u8>,
    ) -> Decision<'a> {
        Decision {
            resolver: "model",
            node_id: node,
            contig_len: 250,
            context: ctx,
            candidates: cands,
            scores,
            margin: (scores.len() >= 2).then(|| (scores[1] - scores[0]).abs()),
            chosen,
        }
    }

    #[test]
    fn rows_hold_label_choice_and_margin() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("log.tsv");
        // ACGTACGT followed by T in the reference; GGGG followed by A and C (ambiguous).
        let reference = "TTACGTACGTTTGGGGATTGGGGC".to_string();
        let mut log = DecisionLog::create(&path, reference).unwrap();
        let node = NodeId::encode(b"ACGT");

        let known = log.label("ACGTACGT", b"AT");
        assert_eq!(
            known,
            GroundTruth::Known {
                base: b'T',
                base_char: 'T'
            }
        );
        log.record(
            &decision(&node, "ACGTACGT", b"AT", &[0.5, 1.75], Some(b'T')),
            &known,
        )
        .unwrap();
        let amb = log.label("GGGG", b"AC");
        assert_eq!(amb, GroundTruth::Ambiguous);
        log.record(&decision(&node, "GGGG", b"AC", &[], None), &amb)
            .unwrap();
        let nf = log.label("CCCCCC", b"AC");
        log.record(
            &decision(&node, "CCCCCC", b"AC", &[2.0, 1.0], Some(b'A')),
            &nf,
        )
        .unwrap();
        log.finish().unwrap();

        let text = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines[0], DECISION_LOG_HEADER);
        assert_eq!(
            lines[1],
            "model\tACGT\t250\t8\t2\tAT\t0.5000,1.7500\t1.2500\tT\tT\tACGTACGT"
        );
        assert_eq!(
            lines[2],
            "model\tACGT\t250\t4\t2\tAC\tNA\tNA\t-\tambiguous\tGGGG"
        );
        assert!(lines[3].ends_with("\tA\tNA\tCCCCCC"), "{}", lines[3]);
        assert_eq!(lines.len(), 4);
        assert!(log.summary().starts_with("Decision log: 3 rows -> "));
        assert!(log
            .summary()
            .ends_with("(label Known 1, chosen = label 1; Ambiguous 1; NotFound 1)"));
    }

    #[test]
    fn create_fails_for_a_missing_directory() {
        let dir = tempfile::tempdir().unwrap();
        let err = DecisionLog::create(&dir.path().join("no/such/log.tsv"), String::new())
            .err()
            .unwrap();
        assert!(err.to_string().contains("Cannot create decision log"));
    }

    #[test]
    fn repeat_cut_rows_are_marked_and_counted() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("log.tsv");
        let mut log = DecisionLog::create(&path, "TTACGTACGTTTGGGGATTGGGGC".to_string()).unwrap();
        let node = NodeId::encode(b"GGGG");
        log.track_cut_inside_repeat();
        assert_eq!(log.repeat_cuts(), Some([0, 0, 0]));

        let amb = log.label("GGGG", b"AC");
        log.record_cut_inside_repeat(&decision(&node, "GGGG", b"AC", &[], None), &amb)
            .unwrap();
        let known = log.label("ACGTACGT", b"AT");
        log.record(
            &decision(&node, "ACGTACGT", b"AT", &[0.5, 1.75], Some(b'T')),
            &known,
        )
        .unwrap();
        log.finish().unwrap();

        let text = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(
            lines[1],
            "model\tGGGG\t250\t4\t2\tAC\tNA\tNA\trepeat\tambiguous\tGGGG"
        );
        assert!(lines[2].contains("\tT\tT\t"), "{}", lines[2]);
        assert_eq!(log.repeat_cuts(), Some([0, 1, 0]));
        assert!(log.summary().ends_with(
            "(label Known 1, chosen = label 1; Ambiguous 1; NotFound 0; \
             cut inside repeat 1: Known 0, Ambiguous 1, NotFound 0)"
        ));
    }
}
