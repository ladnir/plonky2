//! Measure recursive circuit shape with surrogate child keys.
//!
//! Run with `--profile measured|finite [--leaf-degree-bits 10]`.

#![recursion_limit = "256"]

use anyhow::{ensure, Result};
use plonky2::field::goldilocks_field::GoldilocksField as F;
use plonky2::field::types::Field;
use plonky2::fri::reduction_strategies::FriReductionStrategy;
use plonky2::fri::FriCombiner;
use plonky2::gates::noop::NoopGate;
use plonky2::hash::hash_types::HashOut;
use plonky2::hash::merkle_tree::MerkleCap;
use plonky2::plonk::circuit_builder::CircuitBuilder;
use plonky2::plonk::circuit_data::{
    CircuitConfig, CircuitData, CommonCircuitData, VerifierCircuitData, VerifierOnlyCircuitData,
};
use plonky2::plonk::config::PoseidonGoldilocksConfig;
use serde_json::{json, Value};
use structopt::StructOpt;

const D: usize = 2;
const PUBLIC_WORDS: usize = 68;
const INNER_NAMES: [&str; 5] = [
    "leaf",
    "standard_1",
    "standard_2",
    "standard_3",
    "high_rate",
];
const RETUNE_DOMAIN: &[u8] = b"monad-zisk-inner-plonk3-v1";
const LIMITATION: &str = "Same-source circuit geometry estimate with deterministic surrogate child keys. Key constants can change packing and padded rows. An actual-key rebuild is required to establish boundary fit.";

type C = PoseidonGoldilocksConfig;
type Builder = CircuitBuilder<F, D>;
type Common = CommonCircuitData<F, D>;
type InnerVerifier = VerifierCircuitData<F, C, D>;

#[derive(Debug, StructOpt)]
struct Options {
    /// Select measured probe settings or screened finite-bound settings.
    #[structopt(long)]
    profile: String,
    /// Target degree before stock leaf blinding. Zero disables explicit padding.
    #[structopt(long, default_value = "10")]
    leaf_degree_bits: usize,
    /// Override leaf FRI as rate_bits,queries,work_bits,final_poly_bits.
    #[structopt(long)]
    leaf_fri: Option<String>,
    /// Override the three standard stages with the same four FRI parameters.
    #[structopt(long)]
    standard_fri: Option<String>,
    /// Override the high-rate stage with the same four FRI parameters.
    #[structopt(long)]
    high_rate_fri: Option<String>,
    /// Omit stock leaf blinding; privacy then requires the separate terminal.
    #[structopt(long)]
    unblinded_leaf: bool,
}

fn parse_fri_override(value: Option<&str>) -> Result<Option<[usize; 4]>> {
    let Some(value) = value else {
        return Ok(None);
    };
    let fields = value
        .split(',')
        .map(str::parse::<usize>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    ensure!(
        fields.len() == 4,
        "FRI override requires exactly four values"
    );
    let fields: [usize; 4] = fields.try_into().expect("length checked");
    ensure!(
        (1..=16).contains(&fields[0])
            && (1..=128).contains(&fields[1])
            && fields[2] <= 48
            && (4..=12).contains(&fields[3]),
        "FRI override outside the geometry probe limits"
    );
    Ok(Some(fields))
}

fn inner_config(
    profile: &str,
    stage: &str,
    overrides: Option<[usize; 4]>,
    unblinded_leaf: bool,
) -> CircuitConfig {
    let mut config = if stage == "leaf" && !unblinded_leaf {
        CircuitConfig::standard_recursion_zk_config()
    } else {
        CircuitConfig::standard_recursion_config()
    };
    config.num_challenges = 3;
    let fri = &mut config.fri_config;
    fri.combiner = FriCombiner::Affine { batch_levels: 9 };
    let (rate, queries, work) = match (profile, stage) {
        ("measured", "high_rate") => (7, 12, 16),
        ("measured", _) => (3, 28, 16),
        ("finite", "leaf" | "high_rate") => (7, 35, 24),
        ("finite", _) => (5, 47, 24),
        _ => unreachable!("profile is validated by main"),
    };
    fri.rate_bits = rate;
    fri.num_query_rounds = queries;
    fri.proof_of_work_bits = work;
    fri.reduction_strategy = FriReductionStrategy::ConstantArityBits(4, 5);
    if let Some([rate, queries, work, final_bits]) = overrides {
        fri.rate_bits = rate;
        fri.num_query_rounds = queries;
        fri.proof_of_work_bits = work as u32;
        fri.reduction_strategy = FriReductionStrategy::ConstantArityBits(4, final_bits);
    }
    config
}

fn terminal_config() -> CircuitConfig {
    let mut config = CircuitConfig::standard_recursion_config();
    config.security_bits = 1;
    config.num_routed_wires = 37;
    config.num_constants = 16;
    let fri = &mut config.fri_config;
    fri.combiner = FriCombiner::Powers;
    fri.rate_bits = 3;
    fri.cap_height = 0;
    fri.num_query_rounds = 13;
    fri.proof_of_work_bits = 4;
    fri.reduction_strategy = FriReductionStrategy::Fixed(vec![3, 3]);
    config
}

fn set_inner_domain(builder: &mut Builder, name: &str) {
    let separator = RETUNE_DOMAIN
        .iter()
        .copied()
        .map(u64::from)
        .chain(core::iter::once(name.len() as u64))
        .chain(name.bytes().map(u64::from))
        .chain(core::iter::once(3))
        .map(F::from_canonical_u64)
        .collect();
    builder.set_domain_separator(separator);
}

fn leaf(config: CircuitConfig, leaf_degree_bits: usize) -> Builder {
    let mut builder = Builder::new(config);
    let x = builder.add_virtual_target();
    let y = builder.add_virtual_target();
    let product = builder.mul(x, y);
    let sum = builder.add(x, y);
    builder.register_public_inputs(&[product, sum]);
    let zero = builder.zero();
    for _ in 2..PUBLIC_WORDS {
        builder.register_public_input(zero);
    }
    if leaf_degree_bits > 0 {
        let minimum = (1usize << (leaf_degree_bits - 1)) + 1;
        for _ in builder.num_gates()..minimum {
            builder.add_gate(NoopGate, vec![]);
        }
    }
    builder
}

fn wrap(child: &InnerVerifier, config: CircuitConfig) -> Builder {
    let mut builder = Builder::new(config);
    let target = builder.add_virtual_proof_with_pis(&child.common);
    let child_key = builder.constant_verifier_data(&child.verifier_only);
    builder.verify_proof::<C>(&target, &child_key, &child.common);
    builder.register_public_inputs(&target.public_inputs);
    builder
}

// Give every digest and cap element distinct nonzero limbs of the expected shape.
// These constants only exercise the next circuit's target and gate construction.
fn surrogate_key(common: Common, stage: usize) -> InnerVerifier {
    let cap_elements = 1 << common.fri_params.config.cap_height;
    let word = |index: usize| HashOut {
        elements: core::array::from_fn(|limb| {
            F::from_canonical_usize(0x1000_0000 + stage * 0x1000 + index * 4 + limb + 1)
        }),
    };
    InnerVerifier {
        verifier_only: VerifierOnlyCircuitData {
            circuit_digest: word(0),
            constants_sigmas_cap: MerkleCap((1..=cap_elements).map(word).collect()),
        },
        common,
    }
}

fn measure(builder: Builder, name: &str) -> (Common, Value) {
    let before = builder.num_gates();
    let (targets, slots) = builder.constant_target_counts();
    assert_eq!(builder.num_public_inputs(), PUBLIC_WORDS);
    eprintln!("Building {name} geometry with {before} gates before build");
    let CircuitData {
        prover_only,
        common,
        verifier_only: _,
    } = builder.build_with_options::<C>(false);
    drop(prover_only);
    eprintln!(
        "Built {name} geometry with {} padded rows and {} gate constraints",
        common.degree(),
        common.num_gate_constraints
    );

    let config = &common.config;
    let terminal = name == "terminal";
    let fixed_width = common.num_constants + config.num_routed_wires;
    let lookup_width = config.num_challenges * common.num_lookup_polys;
    let (accumulator_width, quotient_width, shifted_openings) = if terminal {
        // Widths of the external terminal protocol. The index uses stock FRI
        // settings to build the circuit shape and never generates a proof.
        (10, 18, 2)
    } else {
        (
            config.num_challenges * (1 + common.num_partial_products),
            config.num_challenges * common.quotient_degree_factor,
            config.num_challenges + lookup_width,
        )
    };
    let opening_width = fixed_width
        + config.num_wires
        + accumulator_width
        + lookup_width
        + quotient_width
        + shifted_openings;
    let params = &common.fri_params;
    let dense_wire_bytes = params.lde_size() as u128 * config.num_wires as u128 * 8;

    let report = json!({
        "stage": name,
        "surrogate_child_key": name != "leaf",
        "gates_before_build": before,
        "constant_targets_before_build": targets,
        "existing_constant_slots_before_build": slots,
        "terminal_mask_rows": if terminal { 512 } else { 0 },
        "padded_rows": common.degree(),
        "degree_bits": common.degree_bits(),
        "num_gate_constraints": common.num_gate_constraints,
        "max_gate_degree": common.constraint_degree(),
        "num_public_inputs": common.num_public_inputs,
        "config": config,
        "folds": params.reduction_arity_bits,
        "degree_schedule": params.degree_schedule(),
        "degree_schedule_scope": if terminal { "stock terminal index only" } else { "inner affine FRI" },
        "extension_openings": opening_width,
        "constant_width": common.num_constants,
        "sigma_width": config.num_routed_wires,
        "fixed_width": fixed_width,
        "wire_width": config.num_wires,
        "accumulator_width": accumulator_width,
        "quotient_degree_factor": common.quotient_degree_factor,
        "quotient_width": quotient_width,
        "lookup_width": lookup_width,
        "shifted_openings": shifted_openings,
        "lde_size": params.lde_size(),
        "dense_wire_bytes": dense_wire_bytes as u64,
        "dense_wire_gib": dense_wire_bytes as f64 / (1u64 << 30) as f64,
    });
    (common, report)
}

fn main() -> Result<()> {
    let options = Options::from_args();
    ensure!(
        matches!(options.profile.as_str(), "measured" | "finite"),
        "profile must be measured or finite"
    );
    ensure!(
        options.leaf_degree_bits <= 19,
        "leaf degree bits must be at most 19"
    );
    let leaf_fri = parse_fri_override(options.leaf_fri.as_deref())?;
    let standard_fri = parse_fri_override(options.standard_fri.as_deref())?;
    let high_rate_fri = parse_fri_override(options.high_rate_fri.as_deref())?;
    let mut stages = Vec::with_capacity(6);
    let mut child = None;
    for (index, name) in INNER_NAMES.into_iter().enumerate() {
        let overrides = match name {
            "leaf" => leaf_fri,
            "high_rate" => high_rate_fri,
            _ => standard_fri,
        };
        let config = inner_config(&options.profile, name, overrides, options.unblinded_leaf);
        let mut builder = match &child {
            None => leaf(config, options.leaf_degree_bits),
            Some(verifier) => wrap(verifier, config),
        };
        set_inner_domain(&mut builder, name);
        let (common, report) = measure(builder, name);
        child = Some(surrogate_key(common, index));
        stages.push(report);
    }
    let mut builder = wrap(
        child.as_ref().expect("high-rate child geometry"),
        terminal_config(),
    );
    builder.enable_terminal_zk_mask_rows();
    let (_, terminal) = measure(builder, "terminal");
    stages.push(terminal);
    let report = json!({
        "profile": options.profile,
        "registration": false,
        "surrogate_key_limitation": LIMITATION,
        "public_words": PUBLIC_WORDS,
        "requested_leaf_degree_bits_before_blinding": options.leaf_degree_bits,
        "requested_fri_overrides": {
            "leaf": leaf_fri,
            "standard": standard_fri,
            "high_rate": high_rate_fri,
        },
        "stock_leaf_blinding": !options.unblinded_leaf,
        "stages": stages,
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
