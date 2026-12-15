//! End-to-end tests of the `pipeline` subcommand on small synthetic genomes.
//!
//! - REQ001: `pipeline` writes `<results-dir>/contigs.fasta`; CLI default k is 31;
//!   `--kmer-length`, `-k` and the hidden alias `--k` set the same k.
//! - REQ002: the training CSV has the 21-column schema, one row per junction
//!   with at least 2 branches of coverage >= 2.
//! - REQ027: `--gen-train-data` fails on a graph without branching nodes.
//! - `junctions.csv` is written with `--analyze` only, not with `--gen-train-data`.
//! - REQ019: two runs with the same inputs write identical contigs and CSV.
//! - REQ047: `--resolver maxcov|oracle` runs and is repeatable.
//! - REQ048: `--gen-train-data` needs `--resolver cut`; `oracle` needs a reference
//!   (`-r`/`--reference`; `-r` means `--reference` in every command).
//! - REQ055: `--decision-log` writes one TSV row per decision of `model` or
//!   `oracle` and leaves contigs.fasta unchanged.

use assert_cmd::cargo::cargo_bin_cmd;
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::{fs, path::Path};

const CSV_COLUMNS: [&str; 21] = [
    "junction_id",
    "contig_id",
    "depth_in_contig",
    "out_degree",
    "in_degree",
    "node_seq",
    "context_seq",
    "branch_A_seq",
    "branch_A_cov",
    "branch_C_seq",
    "branch_C_cov",
    "branch_G_seq",
    "branch_G_cov",
    "branch_T_seq",
    "branch_T_cov",
    "ground_truth",
    "gt_ambiguous",
    "cov_ratio_max",
    "total_reads",
    "k",
    "repeat_len",
];

/// Seeded random ACGT string.
fn random_seq(rng: &mut StdRng, len: usize) -> String {
    (0..len)
        .map(|_| b"ACGT"[rng.gen_range(0..4)] as char)
        .collect()
}

/// Write a single-record FASTA file.
fn write_fasta(path: &Path, seq: &str) {
    fs::write(path, format!(">synthetic\n{seq}\n")).unwrap();
}

/// A 4 kb genome with a 60 bp repeat in three copies, each with its own
/// flanks, so the de Bruijn graph has junctions for any k <= 60.
fn genome_with_repeats() -> String {
    let mut rng = StdRng::seed_from_u64(7);
    let repeat = random_seq(&mut rng, 60);
    let mut genome = random_seq(&mut rng, 1000);
    for _ in 0..3 {
        genome.push_str(&repeat);
        genome.push_str(&random_seq(&mut rng, 1000));
    }
    genome
}

/// Run `pipeline --gen-train-data` and return (results_dir, csv rows as fields).
fn run_pipeline(dir: &Path, k: Option<&str>) -> Vec<Vec<String>> {
    let fasta = dir.join("synthetic.fna");
    write_fasta(&fasta, &genome_with_repeats());
    let results = dir.join("results");
    let train = dir.join("train");

    let mut cmd = cargo_bin_cmd!("dna-assembler");
    cmd.arg("pipeline")
        .arg("--reference")
        .arg(&fasta)
        .args(["--coverage", "30", "--gen-train-data"])
        .arg("--results-dir")
        .arg(&results)
        .arg("--train-data-dir")
        .arg(&train);
    if let Some(k) = k {
        cmd.args(["--kmer-length", k]);
    }
    cmd.assert().success();

    let contigs = fs::read_to_string(results.join("contigs.fasta")).unwrap();
    assert!(contigs.starts_with('>'), "contigs.fasta is not FASTA");
    let bases: String = contigs.lines().filter(|l| !l.starts_with('>')).collect();
    assert!(!bases.is_empty());
    assert!(bases.bytes().all(|b| b"ACGT".contains(&b)));

    let csv = fs::read_to_string(train.join("synthetic_training.csv")).unwrap();
    let mut lines = csv.lines();
    let header: Vec<&str> = lines.next().unwrap().split(',').collect();
    assert_eq!(header, CSV_COLUMNS);
    lines
        .map(|l| l.split(',').map(str::to_string).collect())
        .collect()
}

#[test]
fn pipeline_writes_contigs_and_training_csv_schema() {
    let dir = tempfile::tempdir().unwrap();

    let rows = run_pipeline(dir.path(), Some("21"));

    assert!(
        !rows.is_empty(),
        "expected junction rows for a genome with repeats"
    );
    for row in &rows {
        assert_eq!(row.len(), 21, "row has {} fields: {row:?}", row.len());
        let field = |name: &str| &row[CSV_COLUMNS.iter().position(|c| *c == name).unwrap()];
        assert_eq!(field("k"), "21");
        assert_eq!(field("node_seq").len(), 20);
        assert!(field("context_seq").len() <= 100);
        assert!(field("out_degree").parse::<u8>().unwrap() >= 2);

        let mut covered = 0;
        for base in ["A", "C", "G", "T"] {
            let seq = field(&format!("branch_{base}_seq"));
            let cov = field(&format!("branch_{base}_cov"));
            assert_eq!(seq == "NA", cov == "NA", "seq/cov NA mismatch in {row:?}");
            if seq != "NA" {
                assert!((1..=100).contains(&seq.len()));
                assert!(cov.parse::<u32>().unwrap() >= 2);
                covered += 1;
            }
        }
        assert!(covered >= 2, "row with fewer than 2 branches: {row:?}");
        assert!(["true", "false"].contains(&field("gt_ambiguous").as_str()));
        field("cov_ratio_max").parse::<f64>().unwrap();
        field("repeat_len").parse::<usize>().unwrap();
    }
}

#[test]
fn junctions_csv_is_written_only_with_analyze() {
    let dir = tempfile::tempdir().unwrap();
    let fasta = dir.path().join("synthetic.fna");
    write_fasta(&fasta, &genome_with_repeats());

    let run = |name: &str, flags: &[&std::ffi::OsStr]| {
        let results = dir.path().join(name);
        let output = cargo_bin_cmd!("dna-assembler")
            .arg("pipeline")
            .arg("--reference")
            .arg(&fasta)
            .args(["--kmer-length", "21"])
            .args(flags)
            .arg("--results-dir")
            .arg(&results)
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        (
            results,
            String::from_utf8_lossy(&output.stdout).into_owned(),
        )
    };

    let train = dir.path().join("train");
    let gen_flags = [
        "--gen-train-data".as_ref(),
        "--train-data-dir".as_ref(),
        train.as_os_str(),
    ];
    let (results, stdout) = run("gen", &gen_flags);
    assert!(!stdout.contains("junctions.csv"), "stdout: {stdout}");
    assert!(
        stdout.contains("Branching nodes analyzed: "),
        "stdout: {stdout}"
    );
    assert!(!results.join("junctions.csv").exists());

    let (results, stdout) = run("analyze", &["--analyze".as_ref()]);
    assert!(stdout.contains("junctions.csv"), "stdout: {stdout}");
    assert!(results.join("junctions.csv").exists());
}

#[test]
fn k_outside_2_to_64_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let fasta = dir.path().join("synthetic.fna");
    write_fasta(&fasta, &genome_with_repeats());
    for k in ["1", "65", "100"] {
        for cmd in ["pipeline", "assemble"] {
            let mut c = cargo_bin_cmd!("dna-assembler");
            c.arg(cmd);
            if cmd == "pipeline" {
                c.arg("--reference").arg(&fasta);
            } else {
                c.arg("--input").arg(&fasta);
            }
            let output = c
                .args(["--kmer-length", k])
                .arg("--results-dir")
                .arg(dir.path().join("results"))
                .output()
                .unwrap();
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(!output.status.success(), "{cmd} -k {k} succeeded");
            assert!(stderr.contains("k must be"), "{cmd} -k {k}: {stderr}");
            assert!(!stderr.contains("panicked"), "{cmd} -k {k}: {stderr}");
        }
    }
}

#[test]
fn pipeline_default_k_is_31() {
    let dir = tempfile::tempdir().unwrap();

    let rows = run_pipeline(dir.path(), None);

    assert!(!rows.is_empty());
    assert!(rows.iter().all(|r| r[19] == "31" && r[5].len() == 30));
}

#[test]
fn kmer_length_spellings_give_identical_contigs() {
    let dir = tempfile::tempdir().unwrap();
    let fasta = dir.path().join("synthetic.fna");
    write_fasta(&fasta, &genome_with_repeats());

    let contigs: Vec<Vec<u8>> = ["--kmer-length", "--k", "-k"]
        .iter()
        .enumerate()
        .map(|(i, flag)| {
            let results = dir.path().join(format!("results{i}"));
            cargo_bin_cmd!("dna-assembler")
                .arg("pipeline")
                .arg("--reference")
                .arg(&fasta)
                .args([*flag, "21", "--coverage", "30"])
                .arg("--results-dir")
                .arg(&results)
                .assert()
                .success();
            fs::read(results.join("contigs.fasta")).unwrap()
        })
        .collect();

    assert!(!contigs[0].is_empty());
    assert_eq!(contigs[0], contigs[1], "--k differs from --kmer-length");
    assert_eq!(contigs[0], contigs[2], "-k differs from --kmer-length");
}

#[test]
fn help_shows_kmer_length_and_hides_k_alias() {
    for sub in ["pipeline", "assemble"] {
        let out = cargo_bin_cmd!("dna-assembler")
            .args([sub, "--help"])
            .output()
            .unwrap();
        let help = String::from_utf8(out.stdout).unwrap();
        assert!(help.contains("-k, --kmer-length <K>"), "{sub}: {help}");
        assert!(!help.contains("--k "), "{sub}: --k alias is visible");
        assert!(!help.contains("--k,"), "{sub}: --k alias is visible");
    }
}

#[test]
fn gen_train_data_fails_without_junctions() {
    let dir = tempfile::tempdir().unwrap();
    let fasta = dir.path().join("unique.fna");
    let mut rng = StdRng::seed_from_u64(11);
    write_fasta(&fasta, &random_seq(&mut rng, 2000));

    let output = cargo_bin_cmd!("dna-assembler")
        .arg("pipeline")
        .arg("--reference")
        .arg(&fasta)
        .args([
            "--kmer-length",
            "21",
            "--coverage",
            "30",
            "--gen-train-data",
        ])
        .arg("--results-dir")
        .arg(dir.path().join("results"))
        .arg("--train-data-dir")
        .arg(dir.path().join("train"))
        .assert()
        .failure()
        .get_output()
        .clone();

    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("No branching nodes found"),
        "stderr: {stderr}"
    );
    assert!(stderr.contains("lowering k"), "stderr: {stderr}");
}

#[test]
fn pipeline_output_is_identical_across_runs() {
    let (a, b) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());

    let rows_a = run_pipeline(a.path(), Some("21"));
    let rows_b = run_pipeline(b.path(), Some("21"));

    assert_eq!(rows_a, rows_b, "training CSV differs between runs");
    let contigs = |dir: &Path| fs::read_to_string(dir.join("results/contigs.fasta")).unwrap();
    assert_eq!(
        contigs(a.path()),
        contigs(b.path()),
        "contigs.fasta differs"
    );
}

/// Run `pipeline` without training data and return contigs.fasta.
/// ONNX model passed to `--resolver model` in the tests.
#[cfg(feature = "ml")]
const MODEL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/models/mv1_group_a_farthest.onnx"
);

fn pipeline_contigs(dir: &Path, resolver: &str) -> String {
    let fasta = dir.join("synthetic.fna");
    write_fasta(&fasta, &genome_with_repeats());
    let results = dir.join("results");
    cargo_bin_cmd!("dna-assembler")
        .arg("pipeline")
        .arg("--reference")
        .arg(&fasta)
        .args([
            "--kmer-length",
            "21",
            "--coverage",
            "30",
            "--resolver",
            resolver,
        ])
        .args(model_args(resolver))
        .arg("--results-dir")
        .arg(&results)
        .assert()
        .success();
    fs::read_to_string(results.join("contigs.fasta")).unwrap()
}

/// `--model <file>` for `--resolver model`, nothing for the others.
fn model_args(resolver: &str) -> Vec<String> {
    #[cfg(feature = "ml")]
    if resolver == "model" {
        return vec!["--model".into(), MODEL.into()];
    }
    let _ = resolver;
    Vec::new()
}

/// Resolvers that join contigs in this build.
fn joining_resolvers() -> Vec<&'static str> {
    #[allow(unused_mut)]
    let mut out = vec!["maxcov", "oracle"];
    #[cfg(feature = "ml")]
    out.push("model");
    out
}

#[test]
fn joining_resolvers_are_repeatable() {
    for resolver in joining_resolvers() {
        let (a, b) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let first = pipeline_contigs(a.path(), resolver);
        assert!(
            first.starts_with('>'),
            "{resolver}: contigs.fasta is not FASTA"
        );
        assert_eq!(first, pipeline_contigs(b.path(), resolver), "{resolver}");
    }
}

#[test]
fn gen_train_data_requires_cut_resolver() {
    let dir = tempfile::tempdir().unwrap();
    let fasta = dir.path().join("synthetic.fna");
    write_fasta(&fasta, &genome_with_repeats());

    for resolver in ["maxcov", "oracle", "model"] {
        let output = cargo_bin_cmd!("dna-assembler")
            .arg("pipeline")
            .arg("--reference")
            .arg(&fasta)
            .args([
                "--kmer-length",
                "21",
                "--gen-train-data",
                "--resolver",
                resolver,
            ])
            .arg("--results-dir")
            .arg(dir.path().join("results"))
            .arg("--train-data-dir")
            .arg(dir.path().join("train"))
            .assert()
            .failure()
            .get_output()
            .clone();

        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("--resolver cut"), "stderr: {stderr}");
        assert!(stderr.contains("konteksty"), "stderr: {stderr}");
        assert!(!stderr.contains("panicked"), "stderr: {stderr}");
        assert!(
            !dir.path().join("train").exists(),
            "CSV written despite the error"
        );
    }
}

#[test]
fn oracle_without_reference_fails_cleanly() {
    let dir = tempfile::tempdir().unwrap();
    let reads = dir.path().join("reads.fasta");
    write_fasta(&reads, &genome_with_repeats());

    let output = cargo_bin_cmd!("dna-assembler")
        .arg("assemble")
        .arg("--input")
        .arg(&reads)
        .args(["--kmer-length", "21", "--resolver", "oracle"])
        .arg("--results-dir")
        .arg(dir.path().join("results"))
        .assert()
        .failure()
        .get_output()
        .clone();

    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("--reference"), "stderr: {stderr}");
    assert!(!stderr.contains("panicked"), "stderr: {stderr}");

    // With the reference (short -r, as in simulate and pipeline) it succeeds.
    cargo_bin_cmd!("dna-assembler")
        .arg("assemble")
        .arg("--input")
        .arg(&reads)
        .args(["--kmer-length", "21", "--resolver", "oracle"])
        .arg("-r")
        .arg(&reads)
        .arg("--results-dir")
        .arg(dir.path().join("results"))
        .assert()
        .success();
}

#[test]
fn short_r_is_reference_in_every_command() {
    for sub in ["simulate", "assemble", "pipeline"] {
        let out = cargo_bin_cmd!("dna-assembler")
            .args([sub, "--help"])
            .output()
            .unwrap();
        let help = String::from_utf8(out.stdout).unwrap();
        assert!(help.contains("-r, --reference"), "{sub}: {help}");
        assert!(!help.contains("-r, --results-dir"), "{sub}: {help}");
    }
}

/// Run `assemble --resolver model` with extra arguments; returns stderr.
fn assemble_model_fails(dir: &Path, extra: &[&str]) -> String {
    let reads = dir.join("reads.fasta");
    write_fasta(&reads, &genome_with_repeats());
    let output = cargo_bin_cmd!("dna-assembler")
        .arg("assemble")
        .arg("--input")
        .arg(&reads)
        .args(["--kmer-length", "21", "--resolver", "model"])
        .args(extra)
        .arg("--results-dir")
        .arg(dir.join("results"))
        .assert()
        .failure()
        .get_output()
        .clone();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(!stderr.contains("panicked"), "stderr: {stderr}");
    assert!(
        !dir.join("results").exists(),
        "results written despite the error"
    );
    stderr
}

#[cfg(not(feature = "ml"))]
#[test]
fn model_resolver_requires_the_ml_feature() {
    let dir = tempfile::tempdir().unwrap();
    let stderr = assemble_model_fails(dir.path(), &[]);
    assert!(stderr.contains("--features ml"), "stderr: {stderr}");
}

#[cfg(feature = "ml")]
#[test]
fn model_resolver_reports_a_missing_model_file() {
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("missing.onnx");
    let stderr = assemble_model_fails(dir.path(), &["--model", missing.to_str().unwrap()]);
    assert!(
        stderr.contains("Nie znaleziono pliku modelu"),
        "stderr: {stderr}"
    );
    assert!(stderr.contains("missing.onnx"), "stderr: {stderr}");
}

#[cfg(feature = "ml")]
#[test]
fn model_resolver_logs_its_counters() {
    let dir = tempfile::tempdir().unwrap();
    let fasta = dir.path().join("synthetic.fna");
    write_fasta(&fasta, &genome_with_repeats());
    let output = cargo_bin_cmd!("dna-assembler")
        .arg("pipeline")
        .arg("--reference")
        .arg(&fasta)
        .args([
            "--kmer-length",
            "21",
            "--coverage",
            "30",
            "--resolver",
            "model",
        ])
        .args(["--model", MODEL])
        .arg("--results-dir")
        .arg(dir.path().join("results"))
        .assert()
        .success()
        .get_output()
        .clone();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("Branch resolver: model"),
        "stdout: {stdout}"
    );
    assert!(stdout.contains("decisions at"), "stdout: {stdout}");
    assert!(stdout.contains("differs from maxcov"), "stdout: {stdout}");
}

#[cfg(feature = "ml")]
#[test]
fn model_min_margin_zero_equals_no_threshold() {
    let dir = tempfile::tempdir().unwrap();
    let fasta = dir.path().join("synthetic.fna");
    write_fasta(&fasta, &genome_with_repeats());
    let run = |name: &str, extra: &[&str]| {
        let out = dir.path().join(name);
        cargo_bin_cmd!("dna-assembler")
            .arg("pipeline")
            .arg("--reference")
            .arg(&fasta)
            .args([
                "--kmer-length",
                "21",
                "--coverage",
                "30",
                "--resolver",
                "model",
            ])
            .args(["--model", MODEL])
            .args(extra)
            .arg("--results-dir")
            .arg(&out)
            .assert()
            .success();
        fs::read(out.join("contigs.fasta")).unwrap()
    };

    let default = run("default", &[]);
    let zero = run("zero", &["--min-margin", "0"]);

    assert!(!default.is_empty());
    assert_eq!(default, zero);
}

#[cfg(feature = "ml")]
#[test]
fn model_min_margin_cuts_low_margin_decisions() {
    let dir = tempfile::tempdir().unwrap();
    let fasta = dir.path().join("synthetic.fna");
    write_fasta(&fasta, &genome_with_repeats());
    let run = |margin: &str| {
        let out = dir.path().join(format!("results-{margin}"));
        let output = cargo_bin_cmd!("dna-assembler")
            .arg("pipeline")
            .arg("--reference")
            .arg(&fasta)
            .args([
                "--kmer-length",
                "21",
                "--coverage",
                "30",
                "--resolver",
                "model",
            ])
            .args(["--model", MODEL, "--min-margin", margin])
            .arg("--results-dir")
            .arg(&out)
            .assert()
            .success()
            .get_output()
            .clone();
        let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
        let contigs = fs::read_to_string(out.join("contigs.fasta")).unwrap();
        (stdout, contigs)
    };
    let (log0, contigs0) = run("0");
    assert!(log0.contains("min margin 0: cut 0 "), "stdout: {log0}");
    // No model score difference reaches 1e6: every decision is cut, as with cut.
    let (log_max, contigs_max) = run("1000000");
    let decided: usize = log_max
        .split("Model: ")
        .nth(1)
        .and_then(|s| s.split(' ').next())
        .and_then(|n| n.parse().ok())
        .unwrap();
    assert!(decided > 0, "stdout: {log_max}");
    assert!(
        log_max.contains(&format!("min margin 1000000: cut {decided} ")),
        "stdout: {log_max}"
    );
    assert_eq!(contigs_max, pipeline_contigs(dir.path(), "cut"));
    assert_ne!(contigs0, contigs_max);
}

#[test]
fn negative_min_margin_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let output = cargo_bin_cmd!("dna-assembler")
        .args(["assemble", "--input", "reads.fasta", "--min-margin=-1"])
        .arg("--results-dir")
        .arg(dir.path().join("results"))
        .assert()
        .failure()
        .get_output()
        .clone();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("--min-margin"), "stderr: {stderr}");
    assert!(!stderr.contains("panicked"), "stderr: {stderr}");
}

/// Run `pipeline --resolver <resolver>` with extra arguments; returns
/// (stdout, contigs.fasta bytes).
fn pipeline_run(dir: &Path, name: &str, resolver: &str, extra: &[&str]) -> (String, Vec<u8>) {
    let fasta = dir.join("synthetic.fna");
    write_fasta(&fasta, &genome_with_repeats());
    let out = dir.join(name);
    let output = cargo_bin_cmd!("dna-assembler")
        .arg("pipeline")
        .arg("--reference")
        .arg(&fasta)
        .args([
            "--kmer-length",
            "21",
            "--coverage",
            "30",
            "--resolver",
            resolver,
        ])
        .args(model_args(resolver))
        .args(extra)
        .arg("--results-dir")
        .arg(&out)
        .assert()
        .success()
        .get_output()
        .clone();
    (
        String::from_utf8_lossy(&output.stdout).into_owned(),
        fs::read(out.join("contigs.fasta")).unwrap(),
    )
}

#[test]
fn decision_log_keeps_the_contigs_and_writes_one_row_per_decision() {
    #[allow(unused_mut)]
    let mut resolvers = vec!["oracle"];
    #[cfg(feature = "ml")]
    resolvers.push("model");
    for resolver in resolvers {
        let dir = tempfile::tempdir().unwrap();
        let tsv = dir.path().join("decisions.tsv");
        let (log_plain, plain) = pipeline_run(dir.path(), "plain", resolver, &[]);
        let (log_tsv, logged) = pipeline_run(
            dir.path(),
            "logged",
            resolver,
            &["--decision-log", tsv.to_str().unwrap()],
        );

        assert_eq!(plain, logged, "{resolver}: contigs differ with the log");
        assert!(!log_plain.contains("Decision log"), "{log_plain}");
        assert!(!log_plain.contains("Oracle:"), "{log_plain}");

        let text = fs::read_to_string(&tsv).unwrap();
        let mut lines = text.lines();
        assert_eq!(
            lines.next().unwrap(),
            "resolver\tnode_seq\tcontig_len\tctx_len\tn_cand\tcands\tscores\tmargin\tchosen\tlabel\tctx_seq"
        );
        let rows: Vec<&str> = lines.collect();
        assert!(!rows.is_empty(), "{resolver}: no decisions");
        assert!(rows.iter().all(|r| r.starts_with(resolver)));
        assert!(
            log_tsv.contains(&format!("Decision log: {} rows -> ", rows.len())),
            "{log_tsv}"
        );
        let prefix = if resolver == "oracle" {
            "Oracle: "
        } else {
            "Model: "
        };
        assert!(
            log_tsv.contains(&format!("{prefix}{} decisions at", rows.len())),
            "{log_tsv}"
        );
    }
}

#[test]
fn decision_log_needs_a_deciding_resolver_and_a_reference() {
    let dir = tempfile::tempdir().unwrap();
    let fasta = dir.path().join("synthetic.fna");
    write_fasta(&fasta, &genome_with_repeats());
    let tsv = dir.path().join("decisions.tsv");
    let results = dir.path().join("results");
    let check = |stderr: &[u8], needle: &str| {
        let stderr = String::from_utf8_lossy(stderr);
        assert!(stderr.contains("--decision-log"), "stderr: {stderr}");
        assert!(stderr.contains(needle), "stderr: {stderr}");
        assert!(!stderr.contains("panicked"), "stderr: {stderr}");
        assert!(!tsv.exists(), "decision log written despite the error");
        assert!(!results.exists(), "results written despite the error");
    };

    for resolver in ["cut", "maxcov"] {
        let out = cargo_bin_cmd!("dna-assembler")
            .arg("pipeline")
            .arg("--reference")
            .arg(&fasta)
            .args(["--kmer-length", "21", "--resolver", resolver])
            .arg("--decision-log")
            .arg(&tsv)
            .arg("--results-dir")
            .arg(&results)
            .assert()
            .failure()
            .get_output()
            .clone();
        check(&out.stderr, "--resolver model");
    }

    // assemble without --reference has no labels to write.
    let out = cargo_bin_cmd!("dna-assembler")
        .arg("assemble")
        .arg("--input")
        .arg(&fasta)
        .args(["--kmer-length", "21", "--resolver", "model"])
        .arg("--decision-log")
        .arg(&tsv)
        .arg("--results-dir")
        .arg(&results)
        .assert()
        .failure()
        .get_output()
        .clone();
    check(&out.stderr, "--reference");
}
