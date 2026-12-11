//! Run with `--repetitions 2|3 --leaf-degree-bits 10 --out <new-directory>`.
//! Use `--terminal-constant-slots 4|8|16` to change terminal ConstantGate packing.
//! Use `--affine-inner` for affine inner FRI and `--public-words 2|68` for statement width.
//! Add `--verify` and pass the same options to replay the saved proof chain.

#![recursion_limit = "256"]

use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, ensure, Context, Result};
use plonky2::field::types::{Field, PrimeField64};
use plonky2::fri::reduction_strategies::FriReductionStrategy;
use plonky2::fri::FriCombiner;
use plonky2::gates::noop::NoopGate;
use plonky2::iop::witness::{PartialWitness, WitnessWrite};
use plonky2::plonk::circuit_builder::CircuitBuilder;
use plonky2::plonk::circuit_data::{CircuitConfig, VerifierCircuitData};
use plonky2::plonk::config::PoseidonGoldilocksConfig;
use plonky2::plonk::proof::{ProofWithPublicInputs, ProofWithPublicInputsTarget};
use plonky2::terminal_zk::{Batching, FixedColumns, Parameters, Proof, Prover, F};
use plonky2::util::serialization::DefaultGateSerializer;
use serde_json::{json, Value};
use structopt::StructOpt;

const D: usize = 2;
const DEFAULT_TERMINAL_CONSTANT_SLOTS: usize = 2;
const STATEMENT: [u64; 2] = [42, 13];
const INTERFACE_SCOPE: &str = "Synthetic multiplication and recursion with a reduced-parameter terminal proof. This probe exercises public-input and verifier geometry and makes no ZisK or security claim.";
const MAX_ARTIFACT_BYTES: u64 = 64 * 1024 * 1024;
const RETUNE_DOMAIN: &[u8] = b"monad-zisk-inner-plonk3-v1";
const SCOPE: &str = "Synthetic multiplication and stock Poseidon recursion with a reduced-parameter terminal proof. The three-repetition stages use a separate registration. The probe makes no ZisK or security claim.";

type InnerProof = ProofWithPublicInputs<F, PoseidonGoldilocksConfig, D>;
type InnerVerifier = VerifierCircuitData<F, PoseidonGoldilocksConfig, D>;
type Builder = CircuitBuilder<F, D>;

#[derive(Debug, StructOpt)]
struct Options {
    #[structopt(long)]
    repetitions: usize,
    /// Use affine FRI in all five inner proofs.
    #[structopt(long)]
    affine_inner: bool,
    /// Width of the synthetic public vector, including zero padding.
    #[structopt(long, default_value = "2")]
    public_words: usize,
    /// Target degree before stock blinding. Use zero to omit explicit no-op padding.
    #[structopt(long, default_value = "10")]
    leaf_degree_bits: usize,
    /// ConstantGate slots per row in the terminal circuit.
    #[structopt(long, default_value = "2")]
    terminal_constant_slots: usize,
    #[structopt(long, parse(from_os_str))]
    out: PathBuf,
    /// Verify saved artifacts against verifiers rebuilt from this source.
    #[structopt(long)]
    verify: bool,
}

struct InnerStage {
    proof: InnerProof,
    verifier: InnerVerifier,
}

fn inner_config(options: &Options, name: &str) -> CircuitConfig {
    let mut config = if name == "leaf" {
        CircuitConfig::standard_recursion_zk_config()
    } else {
        CircuitConfig::standard_recursion_config()
    };
    config.num_challenges = options.repetitions;
    if options.affine_inner {
        config.fri_config.combiner = FriCombiner::Affine { batch_levels: 9 };
    }
    if name == "high_rate" {
        config.fri_config.rate_bits = 7;
        config.fri_config.num_query_rounds = 12;
    }
    config
}

fn set_inner_domain(builder: &mut Builder, name: &str, repetitions: usize) {
    if repetitions == 3 {
        let separator = RETUNE_DOMAIN
            .iter()
            .copied()
            .map(|byte| u64::from(byte))
            .chain(core::iter::once(name.len() as u64))
            .chain(name.bytes().map(u64::from))
            .chain(core::iter::once(3))
            .map(F::from_canonical_u64)
            .collect();
        builder.set_domain_separator(separator);
    }
}

fn leaf(options: &Options) -> Result<(Builder, PartialWitness<F>)> {
    let mut builder = Builder::new(inner_config(options, "leaf"));
    let x = builder.add_virtual_target();
    let y = builder.add_virtual_target();
    let product = builder.mul(x, y);
    let sum = builder.add(x, y);
    builder.register_public_inputs(&[product, sum]);
    if options.public_words > STATEMENT.len() {
        let zero = builder.zero();
        for _ in STATEMENT.len()..options.public_words {
            builder.register_public_input(zero);
        }
    }
    if options.leaf_degree_bits > 0 {
        let minimum = (1usize << (options.leaf_degree_bits - 1)) + 1;
        for _ in builder.num_gates()..minimum {
            builder.add_gate(NoopGate, vec![]);
        }
    }
    let mut witness = PartialWitness::new();
    witness.set_target(x, F::from_canonical_u64(6))?;
    witness.set_target(y, F::from_canonical_u64(7))?;
    Ok((builder, witness))
}

fn wrap(child: &InnerVerifier, config: CircuitConfig) -> (Builder, ProofWithPublicInputsTarget<D>) {
    let mut builder = Builder::new(config);
    let target = builder.add_virtual_proof_with_pis(&child.common);
    let child_key = builder.constant_verifier_data(&child.verifier_only);
    builder.verify_proof::<PoseidonGoldilocksConfig>(&target, &child_key, &child.common);
    builder.register_public_inputs(&target.public_inputs);
    (builder, target)
}

fn read_artifact(path: &Path) -> Result<Vec<u8>> {
    let file = fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut bytes = Vec::new();
    file.take(MAX_ARTIFACT_BYTES + 1).read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 <= MAX_ARTIFACT_BYTES,
        "artifact too large"
    );
    Ok(bytes)
}

fn write_new(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .with_context(|| format!("create {}", path.display()))?;
    file.write_all(bytes)
        .with_context(|| format!("write {}", path.display()))
}

fn complete_inner(
    name: &str,
    mut builder: Builder,
    witness: PartialWitness<F>,
    expected: &[F],
    options: &Options,
    out: &Path,
) -> Result<(InnerStage, Value)> {
    set_inner_domain(&mut builder, name, options.repetitions);
    let before = builder.num_gates();
    ensure!(
        builder.num_public_inputs() == expected.len(),
        "public input arity changed"
    );
    let key_path = out.join(format!("{name}.verifier.bin"));
    let proof_path = out.join(format!("{name}.proof.bin"));

    let (verifier, proof) = if options.verify {
        eprintln!("Rebuilding {name} with {before} gates before build");
        let verifier = builder.build_verifier::<PoseidonGoldilocksConfig>();
        let rebuilt_key = verifier
            .to_bytes(&DefaultGateSerializer)
            .map_err(|error| anyhow!("encode {name} verifier: {error:?}"))?;
        ensure!(
            read_artifact(&key_path)? == rebuilt_key,
            "{name} verifier differs from rebuild"
        );
        let bytes = read_artifact(&proof_path)?;
        let proof = InnerProof::from_bytes(bytes.clone(), &verifier.common)?;
        ensure!(proof.to_bytes() == bytes, "noncanonical {name} proof");
        (verifier, proof)
    } else {
        eprintln!("Building {name} with {before} gates before build");
        let data = builder.build::<PoseidonGoldilocksConfig>();
        eprintln!("Proving {name} with {} padded rows", data.common.degree());
        let proof = data
            .prove(witness)
            .with_context(|| format!("prove {name}"))?;
        (data.verifier_data(), proof)
    };

    ensure!(
        proof.public_inputs == expected,
        "{name} public inputs changed"
    );
    verifier
        .verify(proof.clone())
        .with_context(|| format!("verify {name}"))?;
    let raw = proof.to_bytes();
    let compressed = proof
        .clone()
        .compress(&verifier.verifier_only.circuit_digest, &verifier.common)?;
    let compressed_bytes = compressed.to_bytes().len();
    verifier.verify_compressed(compressed)?;
    if !options.verify {
        let key = verifier
            .to_bytes(&DefaultGateSerializer)
            .map_err(|error| anyhow!("encode {name} verifier: {error:?}"))?;
        write_new(&key_path, &key)?;
        write_new(&proof_path, &raw)?;
    }

    let common = &verifier.common;
    let common_bytes = common
        .to_bytes(&DefaultGateSerializer)
        .map_err(|error| anyhow!("encode {name} common data: {error:?}"))?;
    let openings = &proof.proof.openings;
    let fixed = openings.constants.len() + openings.plonk_sigmas.len();
    let accumulators =
        openings.plonk_zs.len() + openings.partial_products.len() + openings.lookup_zs.len();
    let shifted = openings.plonk_zs_next.len() + openings.lookup_zs_next.len();
    let at_zeta = fixed + openings.wires.len() + accumulators + openings.quotient_polys.len();
    let mut report = json!({
        "stage": name,
        "gates_before_build": before,
        "padded_rows": common.degree(),
        "degree_bits": common.degree_bits(),
        "routed_wires": common.config.num_routed_wires,
        "repetitions": common.config.num_challenges,
        "zero_knowledge": common.config.zero_knowledge,
        "rate_bits": common.config.fri_config.rate_bits,
        "queries": common.config.fri_config.num_query_rounds,
        "work_bits": common.config.fri_config.proof_of_work_bits,
        "folds": common.fri_params.reduction_arity_bits,
        "constant_width": openings.constants.len(),
        "sigma_width": openings.plonk_sigmas.len(),
        "fixed_width": fixed,
        "wire_width": openings.wires.len(),
        "accumulator_width": accumulators,
        "grand_product_width": openings.plonk_zs.len(),
        "partial_product_width": openings.partial_products.len(),
        "quotient_width": openings.quotient_polys.len(),
        "openings_at_zeta": at_zeta,
        "shifted_openings": shifted,
        "extension_openings": at_zeta + shifted,
        "raw_proof_bytes": raw.len(),
        "compressed_proof_bytes": compressed_bytes,
        "common_data_keccak256": keccak_hash::keccak(common_bytes).to_fixed_bytes(),
        "circuit_digest": verifier.verifier_only.circuit_digest.elements.map(|element| element.to_canonical_u64()),
    });
    if options.affine_inner {
        report["degree_schedule"] = json!(common.fri_params.degree_schedule());
    }
    Ok((InnerStage { proof, verifier }, report))
}

fn terminal(
    child: &InnerStage,
    expected: &[F],
    out: &Path,
    verify: bool,
    constant_slots: Option<usize>,
) -> Result<Value> {
    let mut config = CircuitConfig::standard_recursion_config();
    config.security_bits = 1;
    config.num_routed_wires = 37;
    if let Some(slots) = constant_slots {
        config.num_constants = slots;
    }
    config.fri_config.combiner = FriCombiner::Powers;
    config.fri_config.rate_bits = 3;
    config.fri_config.cap_height = 0;
    config.fri_config.num_query_rounds = 13;
    config.fri_config.proof_of_work_bits = 4;
    config.fri_config.reduction_strategy = FriReductionStrategy::Fixed(vec![3, 3]);
    let (builder, target) = wrap(&child.verifier, config);
    let before = builder.num_gates();
    let constant_counts = constant_slots.map(|_| builder.constant_target_counts());
    let params = Parameters {
        batching: Batching::Affine,
        fixed_columns: FixedColumns::Derived,
        rate_bits: 3,
        queries: 13,
        work_bits: 4,
        folds: vec![3, 3],
    };
    eprintln!("Building terminal with {before} gates before build");
    let prover = Prover::build(builder, params)?;
    let verifier = prover.verifier();
    let common = verifier.common();
    let packet_path = out.join("terminal.packet.bin");
    let (packet, proof) = if verify {
        let packet = read_artifact(&packet_path)?;
        verifier.verify_bytes(&packet, expected)?;
        let proof = Proof::from_bytes(&packet, verifier, expected)?;
        (packet, proof)
    } else {
        eprintln!("Proving terminal with {} padded rows", common.degree());
        let mut witness = PartialWitness::new();
        witness.set_proof_with_pis_target(&target, &child.proof)?;
        let proof = prover.prove(witness)?;
        let packet = proof.to_bytes(verifier)?;
        verifier.verify_bytes(&packet, expected)?;
        write_new(&packet_path, &packet)?;
        (packet, proof)
    };

    let params = verifier.parameters();
    let bound = verifier.payload_upper_bound()?;
    ensure!(
        packet.len() <= bound,
        "terminal packet exceeds calculated bound"
    );
    let initial = &proof.queries[0].initial;
    let mut report = json!({
        "stage": "terminal",
        "gates_before_build": before,
        "terminal_mask_rows": 512,
        "padded_rows": common.degree(),
        "degree_bits": common.degree_bits(),
        "routed_wires": common.config.num_routed_wires,
        "repetitions": common.config.num_challenges,
        "batching": "affine",
        "fixed_columns": "derived",
        "rate_bits": params.rate_bits,
        "queries": params.queries,
        "work_bits": params.work_bits,
        "folds": params.folds,
        "degree_schedule": params.degree_schedule(common.degree())?,
        "constant_width": common.num_constants,
        "sigma_width": common.config.num_routed_wires,
        "fixed_width": common.num_constants + common.config.num_routed_wires,
        "wire_width": common.config.num_wires,
        "accumulator_width": 10,
        "grand_product_width": 2,
        "partial_product_width": 8,
        "quotient_width": 18,
        "quotient_mask_width": 2,
        "initial_row_widths_with_salts": initial.values.each_ref().map(Vec::len),
        "openings_at_zeta": proof.openings.len() - 2,
        "shifted_openings": 2,
        "extension_openings": proof.openings.len(),
        "fixed_coefficient_bytes": verifier.fixed_coefficient_bytes(),
        "payload_bytes": packet.len(),
        "payload_upper_bound_bytes": bound,
        "registration_digest": verifier.registration_digest(),
    });
    if let Some((targets, existing_slots)) = constant_counts {
        report["constant_targets_before_build"] = json!(targets);
        report["existing_constant_slots_before_build"] = json!(existing_slots);
    }
    Ok(report)
}

fn output_directory(path: &Path, verify: bool) -> Result<PathBuf> {
    let absolute = std::env::current_dir()?.join(path);
    let output = if verify {
        absolute.canonicalize()?
    } else {
        let parent = absolute
            .parent()
            .context("output requires a parent directory")?;
        let name = absolute
            .file_name()
            .context("output requires a directory name")?;
        parent.canonicalize()?.join(name)
    };
    for directory in output.ancestors() {
        ensure!(
            !directory.join(".git").exists(),
            "output must be outside Git checkouts"
        );
    }
    if verify {
        ensure!(output.is_dir(), "output is not a directory");
    } else {
        fs::create_dir(&output)
            .with_context(|| format!("create fresh directory {}", output.display()))?;
    }
    Ok(output)
}

fn main() -> Result<()> {
    let options = Options::from_args();
    ensure!(
        (2..=3).contains(&options.repetitions),
        "repetitions must be 2 or 3"
    );
    ensure!(
        options.leaf_degree_bits <= 16,
        "leaf degree bits must be at most 16"
    );
    ensure!(
        matches!(options.terminal_constant_slots, 2 | 4 | 8 | 16),
        "terminal constant slots must be 2, 4, 8, or 16"
    );
    ensure!(
        matches!(options.public_words, 2 | 68),
        "public words must be 2 or 68"
    );
    let constant_slots = (options.terminal_constant_slots != DEFAULT_TERMINAL_CONSTANT_SLOTS)
        .then_some(options.terminal_constant_slots);
    let out = output_directory(&options.out, options.verify)?;
    let mut statement = STATEMENT.to_vec();
    statement.resize(options.public_words, 0);
    let expected: Vec<_> = statement
        .iter()
        .copied()
        .map(F::from_canonical_u64)
        .collect();
    let (builder, witness) = leaf(&options)?;
    let (mut child, leaf_report) =
        complete_inner("leaf", builder, witness, &expected, &options, &out)?;
    let mut stages = vec![leaf_report];
    for name in ["standard_1", "standard_2", "standard_3", "high_rate"] {
        let (builder, target) = wrap(&child.verifier, inner_config(&options, name));
        let mut witness = PartialWitness::new();
        if !options.verify {
            witness.set_proof_with_pis_target(&target, &child.proof)?;
        }
        let (stage, stage_report) =
            complete_inner(name, builder, witness, &expected, &options, &out)?;
        child = stage;
        stages.push(stage_report);
    }
    stages.push(terminal(
        &child,
        &expected,
        &out,
        options.verify,
        constant_slots,
    )?);

    let nondefault_public_words = options.public_words != STATEMENT.len();
    let scope = if options.affine_inner || nondefault_public_words {
        INTERFACE_SCOPE
    } else {
        SCOPE
    };
    let mut report = json!({
        "scope": scope,
        "statement": statement,
        "inner_repetitions": options.repetitions,
        "opt_in_stage_domain": (options.repetitions == 3).then_some("monad-zisk-inner-plonk3-v1"),
        "requested_leaf_degree_bits_before_blinding": options.leaf_degree_bits,
        "stages": stages,
    });
    if let Some(slots) = constant_slots {
        report["terminal_constant_slots"] = json!(slots);
    }
    if options.affine_inner {
        report["affine_inner"] = json!(true);
    }
    if nondefault_public_words {
        report["public_words"] = json!(options.public_words);
    }
    let report_path = out.join("report.json");
    if options.verify {
        let saved: Value = serde_json::from_slice(&read_artifact(&report_path)?)?;
        ensure!(
            report == saved,
            "saved report differs from verified artifacts"
        );
        println!("Verified six saved proofs against rebuilt registrations");
    } else {
        let mut bytes = serde_json::to_vec_pretty(&report)?;
        bytes.push(b'\n');
        write_new(&report_path, &bytes)?;
        println!("Saved six verified proofs to {}", out.display());
    }
    Ok(())
}
