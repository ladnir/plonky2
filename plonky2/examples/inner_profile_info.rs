//! Inspect saved stock Poseidon verifier data without rebuilding circuits.

use std::path::Path;
use std::{env, fs};

use anyhow::{anyhow, ensure, Context, Result};
use plonky2::field::goldilocks_field::GoldilocksField;
use plonky2::plonk::circuit_data::VerifierCircuitData;
use plonky2::plonk::config::PoseidonGoldilocksConfig;
use plonky2::util::serialization::DefaultGateSerializer;
use serde_json::{json, Value};

type InnerVerifier = VerifierCircuitData<GoldilocksField, PoseidonGoldilocksConfig, 2>;

fn inspect(path: &Path) -> Result<Value> {
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let verifier = InnerVerifier::from_bytes(bytes, &DefaultGateSerializer)
        .map_err(|error| anyhow!("decode {}: {error:?}", path.display()))?;
    let common = &verifier.common;
    let params = &common.fri_params;
    let degree_schedule = params
        .checked_degree_schedule()
        .with_context(|| format!("invalid degree schedule in {}", path.display()))?;
    let config = &params.config;
    Ok(json!({
        "path": path.display().to_string(),
        "n": common.degree(),
        "num_gate_constraints": common.num_gate_constraints,
        "G": common.num_gate_constraints,
        "num_public_inputs": common.num_public_inputs,
        "num_challenges": common.config.num_challenges,
        "num_wires": common.config.num_wires,
        "num_routed_wires": common.config.num_routed_wires,
        "num_constants": common.num_constants,
        "num_partial_products_per_challenge": common.num_partial_products,
        "num_lookup_polynomials_per_challenge": common.num_lookup_polys,
        "quotient_degree_factor": common.quotient_degree_factor,
        "queries": config.num_query_rounds,
        "work_bits": config.proof_of_work_bits,
        "rate_bits": config.rate_bits,
        "lde_size": params.lde_size(),
        "hiding": params.hiding,
        "affine_batch_levels": config.affine_batch_levels(),
        "folds": params.reduction_arity_bits,
        "degree_schedule": degree_schedule,
    }))
}

fn main() -> Result<()> {
    let profiles = env::args_os()
        .skip(1)
        .map(|path| inspect(Path::new(&path)))
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        !profiles.is_empty(),
        "usage: inner_profile_info <verifier.bin> [<verifier.bin> ...]"
    );
    println!("{}", serde_json::to_string_pretty(&profiles)?);
    Ok(())
}
