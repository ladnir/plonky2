//! Save and replay a reduced-parameter terminal proof of a toy multiplication.
//!
//! Run the `prove` and `verify` commands separately, with the same output path:
//! `cargo run -p plonky2 --example terminal_zk_smoke -- prove <new-output-dir>`
//! `cargo run -p plonky2 --example terminal_zk_smoke -- verify <existing-output-dir>`
//! Pass `--affine` after the path in both commands to select affine batching.

use std::fmt::Write;
use std::path::Path;
use std::{env, fs};

use anyhow::{bail, ensure, Context, Result};
use plonky2::field::types::Field;
use plonky2::fri::reduction_strategies::FriReductionStrategy;
use plonky2::iop::target::Target;
use plonky2::iop::witness::{PartialWitness, WitnessWrite};
use plonky2::plonk::circuit_builder::CircuitBuilder;
use plonky2::plonk::circuit_data::CircuitConfig;
use plonky2::terminal_zk::{Batching, FixedColumns, Parameters, Prover, Verifier, F};
use serde_json::{json, Value};

const STATEMENT: u64 = 42;
const SCOPE: &str = "Toy multiplication with reduced security parameters. No ZisK proof is used.";

fn multiplication_circuit(
    batching: Batching,
    fixed_columns: FixedColumns,
) -> Result<(Prover, Target, Target)> {
    let queries = match batching {
        Batching::Powers => 7,
        Batching::Affine => 15,
    };
    let mut config = CircuitConfig::standard_recursion_config();
    config.num_routed_wires = 37;
    config.security_bits = 1;
    config.fri_config.rate_bits = 3;
    config.fri_config.cap_height = 0;
    config.fri_config.num_query_rounds = queries;
    config.fri_config.proof_of_work_bits = 4;
    config.fri_config.reduction_strategy = FriReductionStrategy::Fixed(vec![3, 3]);
    let mut builder = CircuitBuilder::<F, 2>::new(config);
    let x = builder.add_virtual_target();
    let y = builder.add_virtual_target();
    let product = builder.mul(x, y);
    builder.register_public_input(product);
    let copy = builder.add_virtual_target();
    builder.connect(x, copy);
    let square = builder.mul(copy, copy);
    let _ = builder.add(square, y);
    let params = Parameters {
        rate_bits: 3,
        queries,
        work_bits: 4,
        folds: vec![3, 3],
        batching,
        fixed_columns,
    };
    Ok((Prover::build(builder, params)?, x, y))
}

fn registration_hex(verifier: &Verifier) -> String {
    let mut hex = String::with_capacity(64);
    for byte in verifier.registration_digest() {
        write!(hex, "{byte:02x}").unwrap();
    }
    hex
}

fn report(verifier: &Verifier, packet_len: usize) -> Result<Value> {
    let params = verifier.parameters();
    let batching = match params.batching {
        Batching::Powers => "powers",
        Batching::Affine => "affine",
    };
    let bound = verifier.payload_upper_bound()?;
    ensure!(packet_len <= bound, "payload exceeds the registered bound");
    Ok(json!({
        "scope": SCOPE,
        "statement": STATEMENT,
        "rows": verifier.common().degree(),
        "constants": verifier.common().num_constants,
        "openings": verifier.common().num_constants + 202,
        "fixed_coefficients_bytes": verifier.fixed_coefficient_bytes(),
        "degree_schedule": params.degree_schedule(verifier.common().degree())?,
        "parameters": {
            "batching": batching,
            "fixed_columns": if params.fixed_columns == FixedColumns::Derived { "derived" } else { "merkle" },
            "rate_bits": params.rate_bits,
            "queries": params.queries,
            "work_bits": params.work_bits,
            "folds": params.folds,
        },
        "payload_bytes": packet_len,
        "payload_upper_bound_bytes": bound,
        "registration_digest": registration_hex(verifier),
    }))
}

fn prove(output: &Path, batching: Batching, fixed_columns: FixedColumns) -> Result<()> {
    ensure!(!output.try_exists()?, "output path already exists");
    let (prover, x, y) = multiplication_circuit(batching, fixed_columns)?;
    let verifier = prover.verifier();
    let mut witness = PartialWitness::new();
    witness.set_target(x, F::from_canonical_u64(6))?;
    witness.set_target(y, F::from_canonical_u64(7))?;
    let proof = prover.prove(witness)?;
    let packet = proof.to_bytes(verifier)?;
    verifier.verify_bytes(&packet, &[F::from_canonical_u64(STATEMENT)])?;
    let metadata = report(verifier, packet.len())?;

    fs::create_dir(output).with_context(|| format!("create {}", output.display()))?;
    fs::write(output.join("packet.bin"), &packet).context("write packet.bin")?;
    let mut report_bytes = serde_json::to_vec_pretty(&metadata)?;
    report_bytes.push(b'\n');
    fs::write(output.join("report.json"), report_bytes).context("write report.json")?;
    println!("Saved {} proof bytes to {}", packet.len(), output.display());
    Ok(())
}

fn verify(output: &Path, batching: Batching, fixed_columns: FixedColumns) -> Result<()> {
    let (prover, _, _) = multiplication_circuit(batching, fixed_columns)?;
    let verifier = prover.verifier();
    let metadata: Value =
        serde_json::from_slice(&fs::read(output.join("report.json")).context("read report.json")?)?;
    ensure!(
        metadata.get("registration_digest").and_then(Value::as_str)
            == Some(registration_hex(verifier).as_str()),
        "saved registration digest differs from the rebuilt registration"
    );
    let packet = fs::read(output.join("packet.bin")).context("read packet.bin")?;
    verifier.verify_bytes(&packet, &[F::from_canonical_u64(STATEMENT)])?;
    let mut expected = report(verifier, packet.len())?;
    if verifier.parameters().batching == Batching::Powers
        && metadata.get("degree_schedule").is_none()
        && metadata["parameters"].get("batching").is_none()
    {
        // The original powers packet and registration are unchanged. Its
        // saved report predates the two additional descriptive fields.
        expected.as_object_mut().unwrap().remove("degree_schedule");
        expected["parameters"]
            .as_object_mut()
            .unwrap()
            .remove("batching");
    }
    if verifier.parameters().fixed_columns == FixedColumns::Merkle
        && metadata.get("fixed_coefficients_bytes").is_none()
        && metadata["parameters"].get("fixed_columns").is_none()
    {
        expected
            .as_object_mut()
            .unwrap()
            .remove("fixed_coefficients_bytes");
        expected["parameters"]
            .as_object_mut()
            .unwrap()
            .remove("fixed_columns");
    }
    ensure!(
        metadata == expected,
        "saved report differs from verified packet"
    );
    println!(
        "Verified {} saved proof bytes for statement {}",
        packet.len(),
        STATEMENT
    );
    Ok(())
}

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let usage = "usage: terminal_zk_smoke <prove|verify> <output-dir> [--affine] [--derived-fixed]";
    let (Some(command), Some(output)) = (args.next(), args.next()) else {
        bail!(usage);
    };
    let mut batching = Batching::Powers;
    let mut fixed_columns = FixedColumns::Merkle;
    for flag in args {
        if flag == "--affine" && batching == Batching::Powers {
            batching = Batching::Affine;
        } else if flag == "--derived-fixed" && fixed_columns == FixedColumns::Merkle {
            fixed_columns = FixedColumns::Derived;
        } else {
            bail!(usage);
        }
    }
    if command == "prove" {
        prove(Path::new(&output), batching, fixed_columns)
    } else if command == "verify" {
        verify(Path::new(&output), batching, fixed_columns)
    } else {
        bail!(usage)
    }
}
