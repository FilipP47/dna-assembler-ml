//! Branch resolver backed by the exported MV1 model (ONNX, run with tract).
//!
//! Built only with the cargo feature `ml`. The ONNX file comes from
//! `ml/main.py export` and scores one (context, branch) pair per batch row:
//!   - input `context`: `(B, 4, context_len)`, one-hot rows A, C, G, T
//!   - input `branch`: `(B, 4, branch_len)`, same encoding
//!   - output `score`: `(B,)`, higher means more likely the true branch
//!
//! Both window lengths are fixed in the graph and read from it at load time.
//! The encoding matches `JunctionDataset` in `ml/data/dataset.py`: the last
//! `context_len` bases of the context and the first `branch_len` bases of a
//! branch, left-aligned with zero columns on the right; a base outside ACGT
//! (case-insensitive) is a zero column. Global average pooling also averages
//! the padding, so the padding is part of the model's input.
//!
//! At a branching node that is a junction (REQ024: at least two branches
//! pass the coverage filter), `ModelResolver` takes the same inputs the
//! training-data generator writes for that junction (`TrainingDataConfig`):
//! the last `context_len` (100) bases of the contig, and the branches that
//! pass the coverage filter with their first `branch_len` bases. It scores
//! all candidates in one batch and follows the argmax (first base on a tie,
//! in order A, C, G, T). With fewer than two candidates it cuts, like the
//! other resolvers. With a minimum margin (`with_min_margin`) it also cuts
//! when the best score leads the second best by less than that margin; a
//! tie has margin 0, so it is followed at a margin of 0 and cut at any
//! positive margin (REQ054). With `with_decision_log` every decision is also
//! written with the reference label of its context window (REQ055).

use std::collections::HashSet;
use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Context, Result};
use tract_onnx::prelude::*;

use super::decision_log::{Decision, DecisionLog};
use super::junction_features::{covered_branches, Branch};
use super::resolver::BranchResolver;
use super::training_data::TrainingDataConfig;
use crate::core::graph::DeBruijnGraph;
use crate::core::kmer::{NodeId, INDEX_TO_BASE};

/// Runnable ONNX graph of the exported scorer.
type Plan = Arc<TypedRunnableModel>;

/// One-hot encode `seq` into `out`, a row-major `(4, len)` block.
///
/// The first `len` bases are written left-aligned; later columns and bases
/// outside ACGT stay zero. `out` must hold `4 * len` zeros.
pub fn one_hot_into(seq: &str, len: usize, out: &mut [f32]) {
    for (col, base) in seq.bytes().take(len).enumerate() {
        let row = match base.to_ascii_uppercase() {
            b'A' => 0,
            b'C' => 1,
            b'G' => 2,
            b'T' => 3,
            _ => continue,
        };
        out[row * len + col] = 1.0;
    }
}

/// The exported single-branch scorer with its fixed window lengths.
pub struct ModelScorer {
    plan: Plan,
    context_len: usize,
    branch_len: usize,
}

/// Fixed length of input `name` of shape `(batch, 4, length)`.
fn window_of(model: &TypedModel, idx: usize, name: &str) -> Result<usize> {
    let outlet = model.input_outlets()?[idx];
    let node_name = &model.node(outlet.node).name;
    ensure!(
        node_name == name,
        "ONNX input {idx} is '{node_name}', expected '{name}'"
    );
    let shape = &model.input_fact(idx)?.shape;
    ensure!(
        shape.rank() == 3 && shape[1] == 4.to_dim(),
        "ONNX input '{name}' has shape {shape:?}, expected (batch, 4, length)"
    );
    let len = shape[2]
        .to_i64()
        .with_context(|| format!("ONNX input '{name}' has a dynamic length axis"))?;
    Ok(usize::try_from(len)?)
}

impl ModelScorer {
    /// Load and optimize the ONNX scorer at `path`.
    ///
    /// # Errors
    /// The file cannot be read or parsed, or its inputs are not `context` and
    /// `branch` of shape `(batch, 4, fixed length)` (for example a model with
    /// a coverage input).
    pub fn load(path: &Path) -> Result<Self> {
        let model = tract_onnx::onnx()
            .model_for_path(path)
            .and_then(|m| m.into_typed())
            .with_context(|| format!("Cannot load ONNX model: {}", path.display()))?;
        ensure!(
            model.inputs.len() == 2 && model.outputs.len() == 1,
            "ONNX model {} has {} inputs and {} outputs, expected context, branch -> score",
            path.display(),
            model.inputs.len(),
            model.outputs.len()
        );
        let context_len = window_of(&model, 0, "context")?;
        let branch_len = window_of(&model, 1, "branch")?;
        let plan = model.into_optimized()?.into_runnable()?;
        Ok(Self {
            plan,
            context_len,
            branch_len,
        })
    }

    /// Context window of the model (axis 2 of `context`).
    pub fn context_len(&self) -> usize {
        self.context_len
    }

    /// Branch window of the model (axis 2 of `branch`).
    pub fn branch_len(&self) -> usize {
        self.branch_len
    }

    /// Score each branch against the same context in one batch.
    ///
    /// The context is encoded from its last `context_len` bases, each branch
    /// from its first `branch_len` bases.
    ///
    /// # Errors
    /// `branches` is empty, or inference fails.
    pub fn score(&self, context: &str, branches: &[&str]) -> Result<Vec<f32>> {
        let n = branches.len();
        ensure!(n > 0, "no branches to score");
        let (cl, bl) = (self.context_len, self.branch_len);
        let ctx_tail = &context[context.len().saturating_sub(cl)..];

        let mut ctx = vec![0f32; n * 4 * cl];
        let mut br = vec![0f32; n * 4 * bl];
        for (i, branch) in branches.iter().enumerate() {
            one_hot_into(ctx_tail, cl, &mut ctx[i * 4 * cl..(i + 1) * 4 * cl]);
            one_hot_into(branch, bl, &mut br[i * 4 * bl..(i + 1) * 4 * bl]);
        }
        let ctx = Tensor::from_shape(&[n, 4, cl], &ctx)?;
        let br = Tensor::from_shape(&[n, 4, bl], &br)?;
        let out = self.plan.run(tvec!(ctx.into(), br.into()))?;
        let scores: Vec<f32> = out[0]
            .to_plain_array_view::<f32>()?
            .iter()
            .copied()
            .collect();
        ensure!(
            scores.len() == n,
            "model returned {} scores for {n} branches",
            scores.len()
        );
        Ok(scores)
    }
}

/// Index of the highest score; the first one on a tie (as `numpy.argmax`).
fn argmax(scores: &[f32]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for (i, &s) in scores.iter().enumerate() {
        if best.is_none_or(|b| s > scores[b]) {
            best = Some(i);
        }
    }
    best
}

/// Best score minus the second best; `None` with fewer than two scores.
fn margin(scores: &[f32]) -> Option<f32> {
    let (mut first, mut second) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for &s in scores {
        if s > first {
            second = first;
            first = s;
        } else if s > second {
            second = s;
        }
    }
    (scores.len() >= 2).then_some(first - second)
}

/// Index to follow: the argmax (first index on a tie), or `None` when its
/// margin is below `min_margin`. A `min_margin` of 0 never cuts, so a tie is
/// followed; any positive `min_margin` cuts a tie (margin 0).
fn pick(scores: &[f32], min_margin: f32) -> Option<usize> {
    match margin(scores) {
        Some(m) if m < min_margin => None,
        _ => argmax(scores),
    }
}

/// Value at quantile `q` of sorted `values` (nearest rank), `NaN` if empty.
fn quantile(sorted: &[f32], q: f64) -> f32 {
    if sorted.is_empty() {
        return f32::NAN;
    }
    let rank = (q * (sorted.len() - 1) as f64).round() as usize;
    sorted[rank]
}

/// Base index the max-coverage resolver would pick, `None` on a tie.
fn maxcov_choice(branches: &[Branch]) -> Option<usize> {
    let max = branches.iter().map(|b| b.coverage).max()?;
    let mut best = branches.iter().filter(|b| b.coverage == max);
    match (best.next(), best.next()) {
        (Some(b), None) => Some(b.base_idx),
        _ => None,
    }
}

/// Counters of a traversal with `ModelResolver`.
///
/// A branching node with in-degree >= 2 is reached once per incoming path,
/// so it can be decided more than once; `decided` counts decisions,
/// `junctions` distinct nodes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ModelStats {
    /// Decisions at junctions with at least two candidates.
    pub decided: usize,
    /// Distinct junctions (nodes with at least two candidates) among
    /// `decided`.
    pub junctions: usize,
    /// Calls with fewer than two candidates after the coverage filter (cut).
    pub too_few_candidates: usize,
    /// Sum of the candidate counts over `decided` decisions.
    pub candidates: usize,
    /// Decisions where max coverage is tied (maxcov would cut).
    pub maxcov_ties: usize,
    /// Decisions where maxcov has a choice and the model's argmax is another
    /// branch (counted before the margin check).
    pub differs_from_maxcov: usize,
    /// Decisions cut because the margin was below the minimum margin.
    pub below_min_margin: usize,
    /// Wall time spent in encoding and inference.
    pub inference_time: Duration,
}

/// Follows the branch the exported MV1 model scores highest.
pub struct ModelResolver {
    scorer: ModelScorer,
    min_branch_coverage: u32,
    context_window: usize,
    min_margin: f32,
    stats: ModelStats,
    seen: HashSet<NodeId>,
    margins: Vec<f32>,
    log: Option<DecisionLog>,
}

impl ModelResolver {
    /// Load the ONNX scorer at `path` and use the coverage filter and the
    /// context and branch windows of the training data (`cfg`).
    ///
    /// # Errors
    /// See `ModelScorer::load`; also when the model's branch window differs
    /// from `cfg.branch_len`, the length the training rows were cut to.
    pub fn new(path: &Path, cfg: &TrainingDataConfig) -> Result<Self> {
        let scorer = ModelScorer::load(path)?;
        if scorer.branch_len() != cfg.branch_len {
            bail!(
                "ONNX model expects branches of {} bases, the training data has {}",
                scorer.branch_len(),
                cfg.branch_len
            );
        }
        Ok(Self {
            scorer,
            min_branch_coverage: cfg.min_branch_coverage,
            context_window: cfg.context_len,
            min_margin: 0.0,
            stats: ModelStats::default(),
            seen: HashSet::new(),
            margins: Vec::new(),
            log: None,
        })
    }

    /// Cut when the best score leads the second best by less than
    /// `min_margin` (raw scores); 0, the default, never cuts.
    pub fn with_min_margin(mut self, min_margin: f32) -> Self {
        self.min_margin = min_margin;
        self
    }

    /// Write every decision to `log` with the reference label of its context
    /// window (REQ055).
    pub fn with_decision_log(mut self, log: DecisionLog) -> Self {
        self.log = Some(log);
        self
    }

    /// Counters collected so far.
    pub fn stats(&self) -> ModelStats {
        self.stats
    }
}

impl BranchResolver for ModelResolver {
    fn name(&self) -> &'static str {
        "model"
    }

    fn choose(
        &mut self,
        graph: &DeBruijnGraph,
        node_id: &NodeId,
        context: &str,
    ) -> Result<Option<usize>> {
        let Some(node) = graph.nodes.get(node_id) else {
            return Ok(None);
        };
        let covered = covered_branches(
            graph,
            node,
            self.min_branch_coverage,
            self.scorer.branch_len(),
        );
        let branches = covered.branches;
        if branches.len() < 2 {
            self.stats.too_few_candidates += 1;
            return Ok(None);
        }
        // The window the generator writes to the CSV; the model never saw more.
        let ctx = &context[context.len().saturating_sub(self.context_window)..];
        let seqs: Vec<&str> = branches.iter().map(|b| b.sequence.as_str()).collect();
        let start = Instant::now();
        let scores = self.scorer.score(ctx, &seqs)?;
        self.stats.inference_time += start.elapsed();
        let best = argmax(&scores).map(|i| branches[i].base_idx);
        let chosen = pick(&scores, self.min_margin).map(|i| branches[i].base_idx);
        let m = margin(&scores);
        self.margins.extend(m);
        if let Some(log) = &mut self.log {
            let candidates: Vec<u8> = branches
                .iter()
                .map(|b| INDEX_TO_BASE[b.base_idx] as u8)
                .collect();
            let label = log.label(ctx, &candidates);
            let decision = Decision {
                resolver: "model",
                node_id,
                contig_len: context.len(),
                context: ctx,
                candidates: &candidates,
                scores: &scores,
                margin: m,
                chosen: chosen.map(|i| INDEX_TO_BASE[i] as u8),
            };
            log.record(&decision, &label)?;
        }

        self.stats.decided += 1;
        if chosen.is_none() {
            self.stats.below_min_margin += 1;
        }
        if self.seen.insert(node_id.clone()) {
            self.stats.junctions += 1;
        }
        self.stats.candidates += branches.len();
        match maxcov_choice(&branches) {
            None => self.stats.maxcov_ties += 1,
            Some(m) if Some(m) != best => self.stats.differs_from_maxcov += 1,
            Some(_) => {}
        }
        Ok(chosen)
    }

    fn summary(&self) -> Option<String> {
        let s = self.stats;
        let mean = if s.decided > 0 {
            s.candidates as f64 / s.decided as f64
        } else {
            0.0
        };
        let mut sorted = self.margins.clone();
        sorted.sort_by(f32::total_cmp);
        let q: Vec<String> = [0.1, 0.25, 0.5, 0.75, 0.9]
            .iter()
            .map(|&p| format!("{:.4}", quantile(&sorted, p)))
            .collect();
        let line = format!(
            "Model: {} decisions at {} junctions (mean candidates {:.2}), \
             cut with < 2 candidates {}, differs from maxcov {} (maxcov ties {}), \
             inference {:.2} s, min margin {}: cut {} (margin p10/p25/p50/p75/p90 {})",
            s.decided,
            s.junctions,
            mean,
            s.too_few_candidates,
            s.differs_from_maxcov,
            s.maxcov_ties,
            s.inference_time.as_secs_f64(),
            self.min_margin,
            s.below_min_margin,
            q.join("/")
        );
        Some(match &self.log {
            Some(log) => format!("{line}\n{}", log.summary()),
            None => line,
        })
    }

    fn decision_log(&self) -> Option<&DecisionLog> {
        self.log.as_ref()
    }

    fn decision_log_mut(&mut self) -> Option<&mut DecisionLog> {
        self.log.as_mut()
    }

    fn finish(&mut self) -> Result<()> {
        self.log.as_mut().map_or(Ok(()), DecisionLog::finish)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_hot_pads_and_zeroes_unknown_bases() {
        let mut out = vec![0f32; 4 * 6];
        one_hot_into("AcgTN", 6, &mut out);
        let cols: Vec<Option<usize>> = (0..6)
            .map(|c| (0..4).find(|&r| out[r * 6 + c] == 1.0))
            .collect();
        assert_eq!(cols, [Some(0), Some(1), Some(2), Some(3), None, None]);
        assert_eq!(out.iter().sum::<f32>(), 4.0);
    }

    #[test]
    fn one_hot_truncates_to_the_window() {
        let mut out = vec![0f32; 4 * 2];
        one_hot_into("GTA", 2, &mut out);
        assert_eq!(out, [0., 0., 0., 0., 1., 0., 0., 1.]);
    }

    #[test]
    fn argmax_takes_the_first_maximum() {
        assert_eq!(argmax(&[0.1, 0.5, 0.5, -1.0]), Some(1));
        assert_eq!(argmax(&[]), None);
    }

    #[test]
    fn margin_is_best_minus_second_best() {
        assert_eq!(margin(&[0.2, 1.0, 0.5]), Some(0.5));
        assert_eq!(margin(&[1.0, 1.0]), Some(0.0));
        assert_eq!(margin(&[1.0]), None);
    }

    #[test]
    fn pick_cuts_below_the_min_margin() {
        let scores = [0.5, 1.0, 0.25];
        // Margin 0.5: follows the argmax at or below 0.5, cuts above.
        assert_eq!(pick(&scores, 0.0), Some(1));
        assert_eq!(pick(&scores, 0.25), Some(1));
        assert_eq!(pick(&scores, 0.5), Some(1));
        assert_eq!(pick(&scores, 0.75), None);
        // A tie has margin 0: cut by any positive threshold, kept at 0.
        assert_eq!(pick(&[0.5, 0.5], 0.0), Some(0));
        assert_eq!(pick(&[0.5, 0.5], 1e-6), None);
    }

    #[test]
    fn quantile_takes_the_nearest_rank() {
        let v = [0.0, 1.0, 2.0, 3.0, 4.0];
        assert_eq!(quantile(&v, 0.5), 2.0);
        assert_eq!(quantile(&v, 0.9), 4.0);
        assert_eq!(quantile(&v, 0.1), 0.0);
        assert!(quantile(&[], 0.5).is_nan());
    }

    /// Minimal JSON value and parser for the golden fixture (test-only, so
    /// the crate needs no JSON dependency).
    mod json {
        use std::collections::BTreeMap;

        #[derive(Debug, Clone, PartialEq)]
        pub enum Value {
            Null,
            Bool(bool),
            Num(f64),
            Str(String),
            Arr(Vec<Value>),
            Obj(BTreeMap<String, Value>),
        }

        impl Value {
            pub fn get(&self, key: &str) -> &Value {
                match self {
                    Value::Obj(m) => m.get(key).unwrap_or_else(|| panic!("missing key {key}")),
                    _ => panic!("not an object"),
                }
            }
            pub fn str(&self) -> &str {
                match self {
                    Value::Str(s) => s,
                    v => panic!("not a string: {v:?}"),
                }
            }
            pub fn num(&self) -> f64 {
                match self {
                    Value::Num(x) => *x,
                    v => panic!("not a number: {v:?}"),
                }
            }
            pub fn arr(&self) -> &[Value] {
                match self {
                    Value::Arr(a) => a,
                    v => panic!("not an array: {v:?}"),
                }
            }
            pub fn obj(&self) -> &BTreeMap<String, Value> {
                match self {
                    Value::Obj(m) => m,
                    v => panic!("not an object: {v:?}"),
                }
            }
        }

        pub fn parse(text: &str) -> Value {
            let mut p = Parser {
                s: text.as_bytes(),
                i: 0,
            };
            let v = p.value();
            p.ws();
            assert_eq!(p.i, p.s.len(), "trailing data");
            v
        }

        struct Parser<'a> {
            s: &'a [u8],
            i: usize,
        }

        impl Parser<'_> {
            fn ws(&mut self) {
                while self.i < self.s.len() && self.s[self.i].is_ascii_whitespace() {
                    self.i += 1;
                }
            }
            fn eat(&mut self, c: u8) {
                self.ws();
                assert_eq!(self.s[self.i], c, "expected '{}' at {}", c as char, self.i);
                self.i += 1;
            }
            fn lit(&mut self, word: &str, v: Value) -> Value {
                assert!(self.s[self.i..].starts_with(word.as_bytes()));
                self.i += word.len();
                v
            }
            fn value(&mut self) -> Value {
                self.ws();
                match self.s[self.i] {
                    b'{' => {
                        let mut m = BTreeMap::new();
                        self.i += 1;
                        self.ws();
                        if self.s[self.i] == b'}' {
                            self.i += 1;
                            return Value::Obj(m);
                        }
                        loop {
                            self.ws();
                            let Value::Str(k) = self.value() else {
                                panic!("bad key")
                            };
                            self.eat(b':');
                            m.insert(k, self.value());
                            self.ws();
                            self.i += 1;
                            if self.s[self.i - 1] == b'}' {
                                return Value::Obj(m);
                            }
                        }
                    }
                    b'[' => {
                        let mut a = Vec::new();
                        self.i += 1;
                        self.ws();
                        if self.s[self.i] == b']' {
                            self.i += 1;
                            return Value::Arr(a);
                        }
                        loop {
                            a.push(self.value());
                            self.ws();
                            self.i += 1;
                            if self.s[self.i - 1] == b']' {
                                return Value::Arr(a);
                            }
                        }
                    }
                    b'"' => {
                        self.i += 1;
                        let start = self.i;
                        while self.s[self.i] != b'"' {
                            assert_ne!(self.s[self.i], b'\\', "escapes are not supported");
                            self.i += 1;
                        }
                        self.i += 1;
                        Value::Str(String::from_utf8(self.s[start..self.i - 1].to_vec()).unwrap())
                    }
                    b'n' => self.lit("null", Value::Null),
                    b't' => self.lit("true", Value::Bool(true)),
                    b'f' => self.lit("false", Value::Bool(false)),
                    _ => {
                        let start = self.i;
                        while self.i < self.s.len() && b"+-.eE0123456789".contains(&self.s[self.i])
                        {
                            self.i += 1;
                        }
                        let t = std::str::from_utf8(&self.s[start..self.i]).unwrap();
                        Value::Num(t.parse().unwrap_or_else(|_| panic!("bad number {t}")))
                    }
                }
            }
        }
    }

    const ROOT: &str = env!("CARGO_MANIFEST_DIR");
    const MODEL: &str = "models/mv1_group_a_farthest.onnx";

    fn golden() -> json::Value {
        let text =
            std::fs::read_to_string(format!("{ROOT}/tests/fixtures/mv1_golden.json")).unwrap();
        json::parse(&text)
    }

    /// Column-by-column description of a `(4, len)` block, as `channels` in
    /// `ml/training/golden.py`: hot row index or '.' for a zero column.
    fn channels(block: &[f32], len: usize) -> String {
        (0..len)
            .map(|c| match (0..4).find(|&r| block[r * len + c] != 0.0) {
                Some(r) => char::from(b'0' + r as u8),
                None => '.',
            })
            .collect()
    }

    #[test]
    fn golden_encoding_matches_the_dataset() {
        let doc = golden();
        let meta = doc.get("meta");
        let cl = meta.get("context_len").num() as usize;
        let bl = meta.get("branch_len").num() as usize;
        for case in doc.get("cases").arr() {
            let name = case.get("name").str();
            let ctx = case.get("context").str();
            let mut block = vec![0f32; 4 * cl];
            one_hot_into(&ctx[ctx.len().saturating_sub(cl)..], cl, &mut block);
            assert_eq!(
                channels(&block, cl),
                case.get("context_channels").str(),
                "{name}"
            );
            for (base, branch) in case.get("branches").obj() {
                let mut block = vec![0f32; 4 * bl];
                one_hot_into(branch.get("seq").str(), bl, &mut block);
                let expected = case.get("branch_channels").get(base).str();
                assert_eq!(channels(&block, bl), expected, "{name} {base}");
            }
        }
    }

    #[test]
    fn model_windows_match_the_golden_fixture() {
        let scorer = ModelScorer::load(Path::new(&format!("{ROOT}/{MODEL}"))).unwrap();
        let meta = golden().get("meta").clone();
        assert_eq!(scorer.context_len(), meta.get("context_len").num() as usize);
        assert_eq!(scorer.branch_len(), meta.get("branch_len").num() as usize);
        assert_eq!(meta.get("model_hparams").get("cov_feat_dim").num(), 0.0);
    }

    /// Largest |tract - PyTorch| over all golden scores, and whether every
    /// argmax and every candidate list agrees. Printed for the report.
    #[test]
    fn golden_scores_match_pytorch() {
        let scorer = ModelScorer::load(Path::new(&format!("{ROOT}/{MODEL}"))).unwrap();
        let doc = golden();
        let meta = doc.get("meta");
        let tol = meta.get("tolerance").num();
        let min_cov = meta.get("min_branch_coverage").num() as u32;
        let (mut max_diff, mut n_scores) = (0f64, 0usize);
        for case in doc.get("cases").arr() {
            let name = case.get("name").str();
            let branches = case.get("branches").obj();
            // Candidates: coverage filter, base order (BTreeMap keys are A < C < G < T).
            let cand: Vec<&str> = branches
                .iter()
                .filter(|(_, b)| b.get("coverage").num() as u32 >= min_cov)
                .map(|(base, _)| base.as_str())
                .collect();
            let expected: Vec<&str> = case
                .get("candidates")
                .arr()
                .iter()
                .map(|v| v.str())
                .collect();
            assert_eq!(cand, expected, "{name}");
            if cand.len() < 2 {
                assert_eq!(case.get("choice"), &json::Value::Null, "{name}");
                continue;
            }
            let seqs: Vec<&str> = cand.iter().map(|b| branches[*b].get("seq").str()).collect();
            let scores = scorer.score(case.get("context").str(), &seqs).unwrap();
            for (base, got) in cand.iter().zip(&scores) {
                let want = case.get("scores").get(base).num();
                max_diff = max_diff.max((f64::from(*got) - want).abs());
                n_scores += 1;
            }
            let chosen = cand[argmax(&scores).unwrap()];
            assert_eq!(chosen, case.get("choice").str(), "{name}");
        }
        println!("golden: {n_scores} scores, max |tract - torch| = {max_diff:.3e}");
        assert!(
            max_diff <= tol,
            "max |tract - torch| = {max_diff:.3e} > {tol}"
        );
    }
}
