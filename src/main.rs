//! CLI entry point for the DNA assembler.
//!
//! Subcommands:
//!
//! - `simulate`: generate synthetic reads from a reference genome.
//! - `assemble`: build the de Bruijn graph from reads and extract contigs.
//! - `pipeline`: `simulate` and `assemble` in one step.
//!
//! Output layout:
//!
//! - `<results-dir>/` (default `results`): assembly artifacts (`contigs.fasta`,
//!   optional `junctions.csv` and `reads.fasta`), written directly into this
//!   directory with no per-genome subdirectory.
//! - `<train-data-dir>/<genome>_training.csv` (default `data/training`):
//!   training CSVs accumulated across genomes.
//! - `--decision-log <file>`: TSV of the `model` or `oracle` decisions.

use anyhow::Result;
use clap::{Args, Parser, Subcommand, ValueEnum};
use std::path::{Path, PathBuf};

use dna_assembler::{
    join_records, reader_for_path, AnalysisOptions, AssemblerConfig, BranchResolver,
    CutInsideRepeat, CutResolver, DeBruijnGraph, DecisionLog, FastaReader, FastaWriter,
    JunctionAnalyzer, MaxCoverageResolver, MlDataCollector, OracleResolver, RandomReadSimulator,
    ReadParser, ReadSimulator, ReadWriter, SimpleAssembler, SimulatorConfig, TrainingDataConfig,
    TrainingDataGenerator,
};

/// Default directory for training CSVs, shared across all genomes unless
/// overridden with `--train-data-dir`.
const TRAINING_DATA_DIR: &str = "data/training";

/// Top-level CLI struct parsed by clap.
#[derive(Parser)]
#[command(
    name    = "dna-assembler",
    version = "0.3.0",
    about   = "De Bruijn graph DNA assembler - baseline for ML-guided assembly",
    long_about = None,
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

/// What the assembler does at a branching node (`--resolver`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum ResolverArg {
    /// Cut the contig at every branching node (classic assembler, baseline).
    Cut,
    /// Follow the branch with the highest coverage; cut on a tie.
    Maxcov,
    /// Follow the branch the reference labels as correct; needs the reference.
    Oracle,
    /// Follow the branch the exported MV1 model scores highest (ONNX file
    /// from --model); needs a build with `--features ml`.
    Model,
}

/// Default ONNX model for `--resolver model`, relative to the working directory.
const DEFAULT_MODEL: &str = "models/mv1_group_a_farthest.onnx";

/// Reject `--decision-log` with a resolver other than `model` and `oracle`.
fn check_decision_log(arg: ResolverArg, decision_log: Option<&Path>) -> Result<()> {
    if decision_log.is_some() && !matches!(arg, ResolverArg::Model | ResolverArg::Oracle) {
        anyhow::bail!("--decision-log dziala tylko z --resolver model albo --resolver oracle.");
    }
    Ok(())
}

/// Reject `--cut-inside-repeat` with a resolver other than `model` and
/// `maxcov`: `oracle` already cuts where the reference is ambiguous, and `cut`
/// always cuts.
fn check_cut_inside_repeat(arg: ResolverArg, on: bool) -> Result<()> {
    if on && !matches!(arg, ResolverArg::Model | ResolverArg::Maxcov) {
        anyhow::bail!(
            "--cut-inside-repeat dziala tylko z --resolver model albo --resolver maxcov."
        );
    }
    Ok(())
}

/// Wrap `resolver` in `CutInsideRepeat` when `on`.
fn with_cut_inside_repeat(resolver: Box<dyn BranchResolver>, on: bool) -> Box<dyn BranchResolver> {
    if on {
        Box::new(CutInsideRepeat::new(
            resolver,
            &TrainingDataConfig::default(),
        ))
    } else {
        resolver
    }
}

/// Build the resolver selected on the command line.
///
/// `reference` is the reference genome sequence; it is required by `oracle`
/// and by `decision_log`, and its absence is reported as an error. `model`
/// is the ONNX file of `--resolver model` and `min_margin` its
/// `--min-margin`. The `decision_log` file is created here, so a bad path
/// fails before the reads are loaded.
fn make_resolver(
    arg: ResolverArg,
    reference: Option<String>,
    model: &Path,
    min_margin: f32,
    decision_log: Option<&Path>,
) -> Result<Box<dyn BranchResolver>> {
    let cfg = TrainingDataConfig::default();
    check_decision_log(arg, decision_log)?;
    let log = match decision_log {
        None => None,
        Some(path) => {
            let Some(reference) = &reference else {
                anyhow::bail!(
                    "--decision-log wymaga genomu referencyjnego: podaj --reference \
                     (z niego jest etykieta kazdej decyzji)."
                );
            };
            Some(DecisionLog::create(path, reference.clone())?)
        }
    };
    Ok(match arg {
        ResolverArg::Cut => Box::new(CutResolver),
        ResolverArg::Maxcov => Box::new(MaxCoverageResolver::new(&cfg)),
        ResolverArg::Oracle => {
            let Some(reference) = reference else {
                anyhow::bail!(
                    "--resolver oracle wymaga genomu referencyjnego: podaj --reference \
                     (wyrocznia bierze z niego poprawna galaz w kazdym junctionie)."
                );
            };
            let oracle = OracleResolver::new(reference, &cfg);
            Box::new(match log {
                Some(log) => oracle.with_decision_log(log),
                None => oracle,
            })
        }
        ResolverArg::Model => make_model_resolver(model, min_margin, &cfg, log)?,
    })
}

/// Load the ONNX model of `--resolver model`.
#[cfg(feature = "ml")]
fn make_model_resolver(
    path: &Path,
    min_margin: f32,
    cfg: &TrainingDataConfig,
    log: Option<DecisionLog>,
) -> Result<Box<dyn BranchResolver>> {
    if !path.is_file() {
        anyhow::bail!(
            "Nie znaleziono pliku modelu {}: podaj sciezke do pliku .onnx w --model \
             (domyslnie {DEFAULT_MODEL}, wzgledem katalogu roboczego).",
            path.display()
        );
    }
    println!("Loading model: {}", path.display());
    let resolver = dna_assembler::ModelResolver::new(path, cfg)?.with_min_margin(min_margin);
    Ok(Box::new(match log {
        Some(log) => resolver.with_decision_log(log),
        None => resolver,
    }))
}

/// Without the `ml` feature there is no inference engine.
#[cfg(not(feature = "ml"))]
fn make_model_resolver(
    _: &Path,
    _: f32,
    _: &TrainingDataConfig,
    _: Option<DecisionLog>,
) -> Result<Box<dyn BranchResolver>> {
    anyhow::bail!(
        "--resolver model wymaga binarki zbudowanej z obsluga modelu: \
         cargo build --release --features ml."
    );
}

/// Parse `--min-margin`: a finite number >= 0.
fn parse_min_margin(s: &str) -> Result<f32, String> {
    match s.parse::<f32>() {
        Ok(x) if x.is_finite() && x >= 0.0 => Ok(x),
        _ => Err(format!("oczekiwano liczby >= 0, podano '{s}'")),
    }
}

/// Load a reference FASTA as one sequence string; records are joined with a
/// single `N` between them (REQ029).
fn load_reference_string(path: &Path) -> Result<String> {
    String::from_utf8(load_reference(path)?)
        .map_err(|_| anyhow::anyhow!("Reference sequence is not valid UTF-8"))
}

/// Grouped, named arguments for `cmd_pipeline`.
///
/// `Commands::Pipeline` has two `PathBuf` fields (`results_dir`,
/// `train_data_dir`) and three `bool` fields (`analyze`, `save_reads`,
/// `gen_train_data`); as positional arguments two same-typed neighbors could
/// be swapped silently, while field-init shorthand makes a swap a compile error.
struct PipelineArgs {
    k: usize,
    results_dir: PathBuf,
    analyze: bool,
    save_reads: bool,
    gen_train_data: bool,
    train_data_dir: PathBuf,
    resolver: ResolverArg,
    model: PathBuf,
    min_margin: f32,
    decision_log: Option<PathBuf>,
    cut_inside_repeat: bool,
}

/// Shared simulation arguments reused by `simulate` and `pipeline`.
#[derive(Args)]
struct SimArgs {
    /// Reference genome FASTA file
    #[arg(short, long)]
    reference: PathBuf,

    /// Length of each simulated read (bp)
    #[arg(long, default_value = "150")]
    read_length: usize,

    /// Target sequencing coverage (X-fold)
    #[arg(long, default_value = "30")]
    coverage: usize,

    /// PRNG seed for reproducible runs
    #[arg(long, default_value = "42")]
    seed: u64,
}

/// Available subcommands.
#[derive(Subcommand)]
enum Commands {
    /// Simulate sequencing reads from a reference genome FASTA file.
    Simulate {
        #[command(flatten)]
        sim: SimArgs,

        /// Output FASTA file for simulated reads
        #[arg(short, long, default_value = "reads.fasta")]
        output: PathBuf,
    },

    /// Build a de Bruijn graph from reads and extract contigs.
    Assemble {
        /// Input reads file (FASTA: .fa / .fasta / .fna)
        #[arg(short, long)]
        input: PathBuf,

        /// k-mer length (nodes are (k-1)-mers)
        // `--k` is a hidden alias, so scripts that use it keep working.
        #[arg(short = 'k', long = "kmer-length", alias = "k", default_value = "31")]
        k: usize,

        /// Directory for assembly results (contigs.fasta, junctions.csv)
        #[arg(long, default_value = "results")]
        results_dir: PathBuf,

        /// Enable junction analysis and write junctions.csv
        #[arg(long)]
        analyze: bool,

        /// What to do at a branching node: cut, follow the max-coverage branch,
        /// follow the branch labeled by the reference (oracle), or follow the
        /// model's choice
        #[arg(long, value_enum, default_value = "cut")]
        resolver: ResolverArg,

        /// Reference genome FASTA; used only by --resolver oracle and
        /// --decision-log
        #[arg(short, long)]
        reference: Option<PathBuf>,

        /// ONNX model; used only by --resolver model
        #[arg(long, default_value = DEFAULT_MODEL)]
        model: PathBuf,

        /// Minimum margin between the best and the second best model score;
        /// below it the model resolver cuts (0 = no threshold)
        #[arg(long, default_value = "0", value_parser = parse_min_margin)]
        min_margin: f32,

        /// TSV with one row per decision of --resolver model or oracle and
        /// its reference label, and per cut of --cut-inside-repeat (chosen
        /// "repeat"); contigs do not change
        #[arg(long, value_name = "FILE")]
        decision_log: Option<PathBuf>,

        /// Cut at a junction whose context (last 100 nt) lies inside a repeat:
        /// no node after its first has in-degree >= 2 and it does not start at
        /// a source; only with --resolver model or maxcov
        #[arg(long)]
        cut_inside_repeat: bool,
    },

    /// Run simulate then assemble in a single step.
    Pipeline {
        #[command(flatten)]
        sim: SimArgs,

        /// k-mer length (nodes are (k-1)-mers)
        // `--k` is a hidden alias, so scripts that use it keep working.
        #[arg(short = 'k', long = "kmer-length", alias = "k", default_value = "31")]
        k: usize,

        /// Directory for assembly results (contigs.fasta, optional reads.fasta)
        #[arg(long, default_value = "results")]
        results_dir: PathBuf,

        /// Enable junction analysis
        #[arg(long)]
        analyze: bool,

        /// Save the simulated reads inside results_dir
        #[arg(long)]
        save_reads: bool,

        /// Generate ML training data; CSV written to
        /// <train-data-dir>/<genome>_training.csv (default data/training);
        /// one row per resolver decision, with --resolver cut or oracle
        #[arg(long)]
        gen_train_data: bool,

        /// Directory for the generated training CSV (requires --gen-train-data)
        #[arg(long, default_value = TRAINING_DATA_DIR, requires = "gen_train_data")]
        train_data_dir: PathBuf,

        /// What to do at a branching node: cut, follow the max-coverage branch,
        /// follow the branch labeled by the reference (oracle), or follow the
        /// model's choice; training data can only be generated with cut or
        /// oracle
        #[arg(long, value_enum, default_value = "cut")]
        resolver: ResolverArg,

        /// ONNX model; used only by --resolver model
        #[arg(long, default_value = DEFAULT_MODEL)]
        model: PathBuf,

        /// Minimum margin between the best and the second best model score;
        /// below it the model resolver cuts (0 = no threshold)
        #[arg(long, default_value = "0", value_parser = parse_min_margin)]
        min_margin: f32,

        /// TSV with one row per decision of --resolver model or oracle and
        /// its reference label, and per cut of --cut-inside-repeat (chosen
        /// "repeat"); contigs do not change
        #[arg(long, value_name = "FILE")]
        decision_log: Option<PathBuf>,

        /// Cut at a junction whose context (last 100 nt) lies inside a repeat:
        /// no node after its first has in-degree >= 2 and it does not start at
        /// a source; only with --resolver model or maxcov
        #[arg(long)]
        cut_inside_repeat: bool,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Simulate { sim, output } => cmd_simulate(sim, output),

        Commands::Assemble {
            input,
            k,
            results_dir,
            analyze,
            resolver,
            reference,
            model,
            min_margin,
            decision_log,
            cut_inside_repeat,
        } => {
            let mut builder = AssemblerConfig::builder()
                .input(input)
                .k(k)
                .output_dir(results_dir);
            if analyze {
                builder = builder.analysis(AnalysisOptions::all());
            }
            // Only the oracle and the decision log read the reference; load it before the reads so a missing --reference fails fast.
            check_decision_log(resolver, decision_log.as_deref())?;
            check_cut_inside_repeat(resolver, cut_inside_repeat)?;
            let needs_reference = resolver == ResolverArg::Oracle || decision_log.is_some();
            let reference = match reference {
                Some(path) if needs_reference => Some(load_reference_string(&path)?),
                _ => None,
            };
            let resolver = make_resolver(
                resolver,
                reference,
                &model,
                min_margin,
                decision_log.as_deref(),
            )?;
            let mut resolver = with_cut_inside_repeat(resolver, cut_inside_repeat);
            cmd_assemble(builder.build()?, resolver.as_mut())
        }

        Commands::Pipeline {
            sim,
            k,
            results_dir,
            analyze,
            save_reads,
            gen_train_data,
            train_data_dir,
            resolver,
            model,
            min_margin,
            decision_log,
            cut_inside_repeat,
        } => cmd_pipeline(
            sim,
            PipelineArgs {
                k,
                results_dir,
                analyze,
                save_reads,
                gen_train_data,
                train_data_dir,
                resolver,
                model,
                min_margin,
                decision_log,
                cut_inside_repeat,
            },
        ),
    }
}

/// Load a reference genome FASTA into a byte vector; records are joined with
/// a single `N` between them (`join_records`, REQ029).
fn load_reference(path: &Path) -> Result<Vec<u8>> {
    println!("Loading reference: {}", path.display());
    let ref_reads = FastaReader.parse(path)?;
    anyhow::ensure!(!ref_reads.is_empty(), "Reference FASTA is empty");
    let ref_seq = join_records(&ref_reads);
    println!("Reference length: {} bp", ref_seq.len());
    Ok(ref_seq)
}

/// Read a reference genome, simulate reads, and write them to a FASTA file.
fn cmd_simulate(sim: SimArgs, output: PathBuf) -> Result<()> {
    let cfg = SimulatorConfig::builder()
        .reference(sim.reference.clone())
        .read_length(sim.read_length)
        .coverage(sim.coverage)
        .seed(sim.seed)
        .output(output.clone())
        .build()?;

    let ref_seq = load_reference(&sim.reference)?;
    let reads = RandomReadSimulator::from_config(&cfg).simulate(&ref_seq)?;

    FastaWriter::new().write(&reads, &output)?;
    println!("Reads written -> {}", output.display());
    Ok(())
}

/// Load reads, build the de Bruijn graph, traverse it, and write contigs.
fn cmd_assemble(cfg: AssemblerConfig, resolver: &mut dyn BranchResolver) -> Result<()> {
    println!("Loading reads: {}", cfg.input_path.display());
    let reads = reader_for_path(&cfg.input_path)?.parse(&cfg.input_path)?;
    println!("Reads loaded: {}", reads.len());

    println!("Building de Bruijn graph (k={})...", cfg.k);
    let graph = DeBruijnGraph::build(&reads, cfg.k)?;

    let mut analyzer: Option<Box<dyn JunctionAnalyzer>> = cfg
        .analysis
        .map(|opts| Box::new(MlDataCollector::new(opts)) as Box<dyn JunctionAnalyzer>);

    SimpleAssembler.run(&graph, &cfg.output_dir, &mut analyzer, resolver)?;
    Ok(())
}

/// Simulate reads from a reference genome, then assemble them in a single step.
///
/// Assembly results go to `results_dir`.
/// Training data (when `--gen-train-data`) goes to `train_data_dir`
/// (default `data/training/`), independent of `results_dir`, so CSVs
/// accumulate across genome runs.
fn cmd_pipeline(sim: SimArgs, args: PipelineArgs) -> Result<()> {
    let PipelineArgs {
        k,
        results_dir,
        analyze,
        save_reads,
        gen_train_data,
        train_data_dir,
        resolver,
        model,
        min_margin,
        decision_log,
        cut_inside_repeat,
    } = args;

    if gen_train_data && !matches!(resolver, ResolverArg::Cut | ResolverArg::Oracle) {
        anyhow::bail!(
            "--gen-train-data dziala tylko z --resolver cut albo --resolver oracle. Przy maxcov \
             i model kontigi laczylyby sie wedlug heurystyki albo modelu, wiec konteksty w CSV \
             zalezalyby od ich bledow."
        );
    }

    check_decision_log(resolver, decision_log.as_deref())?;
    check_cut_inside_repeat(resolver, cut_inside_repeat)?;

    println!("=== STEP 1: Simulate ===");
    let ref_seq = load_reference(&sim.reference)?;

    let sim_cfg = SimulatorConfig::builder()
        .reference(sim.reference.clone())
        .read_length(sim.read_length)
        .coverage(sim.coverage)
        .seed(sim.seed)
        .output(results_dir.join("reads.fasta"))
        .build()?;

    let reads = RandomReadSimulator::from_config(&sim_cfg).simulate(&ref_seq)?;

    if save_reads {
        std::fs::create_dir_all(&results_dir)?;
        FastaWriter::new().write(&reads, &sim_cfg.output_path)?;
        println!("Reads saved -> {}", sim_cfg.output_path.display());
    }

    println!("\n=== STEP 2: Assemble ===");
    println!("Building de Bruijn graph (k={})...", k);
    let graph = DeBruijnGraph::build(&reads, k)?;

    let ref_str = String::from_utf8(ref_seq)
        .map_err(|_| anyhow::anyhow!("Reference sequence is not valid UTF-8"))?;
    let needs_reference = resolver == ResolverArg::Oracle || decision_log.is_some();
    let resolver_ref = needs_reference.then(|| ref_str.clone());
    let branch_resolver = make_resolver(
        resolver,
        resolver_ref,
        &model,
        min_margin,
        decision_log.as_deref(),
    )?;
    let mut branch_resolver = with_cut_inside_repeat(branch_resolver, cut_inside_repeat);

    let mut analyzer: Option<Box<dyn JunctionAnalyzer>> = if gen_train_data {
        let ref_stem = sim
            .reference
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("reference");
        let csv_path = train_data_dir.join(format!("{}_training.csv", ref_stem));
        println!("Training data -> {}", csv_path.display());
        Some(Box::new(TrainingDataGenerator::new(
            TrainingDataConfig::default(),
            ref_str,
            &csv_path,
            &graph,
        )?) as _)
    } else if analyze {
        Some(Box::new(MlDataCollector::new(AnalysisOptions::all())) as _)
    } else {
        None
    };

    SimpleAssembler.run(
        &graph,
        &results_dir,
        &mut analyzer,
        branch_resolver.as_mut(),
    )?;

    if gen_train_data && graph.branching_node_count() == 0 {
        anyhow::bail!(
            "No branching nodes found in de Bruijn graph (k={}) - training data cannot be generated.\n\
             Try lowering k or increasing coverage.",
            k
        );
    }

    Ok(())
}
