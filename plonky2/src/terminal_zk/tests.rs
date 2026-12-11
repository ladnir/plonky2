use super::*;
use crate::fri::reduction_strategies::FriReductionStrategy;
use crate::iop::target::Target;
use crate::iop::witness::WitnessWrite;
use crate::plonk::circuit_data::CircuitConfig;

#[test]
fn affine_rejects_degree_bounds_that_reach_the_domain() {
    let params = Parameters {
        batching: Batching::Affine,
        fixed_columns: FixedColumns::Merkle,
        rate_bits: 3,
        queries: 15,
        work_bits: 4,
        folds: vec![4, 6],
    };
    assert!(params.validate(10).is_err());
}

fn multiplication_circuit(
    batching: Batching,
    fixed_columns: FixedColumns,
) -> (Prover, Target, Target) {
    let mut config = CircuitConfig::standard_recursion_config();
    config.num_routed_wires = 37;
    config.security_bits = 1;
    config.fri_config.rate_bits = 3;
    config.fri_config.cap_height = 0;
    let queries = if batching == Batching::Affine { 15 } else { 7 };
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
    let prover = Prover::build(
        builder,
        Parameters {
            batching,
            fixed_columns,
            rate_bits: 3,
            queries,
            work_bits: 4,
            folds: vec![3, 3],
        },
    )
    .unwrap();
    (prover, x, y)
}

#[test]
fn terminal_proves_same_statement_with_distinct_witnesses_and_rejects_tampering() {
    check_same_statement_and_rejects_tampering(Batching::Powers, FixedColumns::Merkle);
}

#[test]
fn affine_terminal_proves_same_statement_and_rejects_tampering() {
    check_same_statement_and_rejects_tampering(Batching::Affine, FixedColumns::Merkle);
}

fn check_same_statement_and_rejects_tampering(batching: Batching, fixed_columns: FixedColumns) {
    let (prover, x, y) = multiplication_circuit(batching, fixed_columns);
    let statement = [F::from_canonical_u64(42)];
    let make = |a, b| {
        let mut witness = PartialWitness::new();
        witness.set_target(x, F::from_canonical_u64(a)).unwrap();
        witness.set_target(y, F::from_canonical_u64(b)).unwrap();
        prover.prove(witness).unwrap()
    };
    let first = make(6, 7);
    let second = make(3, 14);
    prover.verifier().verify(&first, &statement).unwrap();
    prover.verifier().verify(&second, &statement).unwrap();
    assert_ne!(first.nonce, second.nonce);
    assert_ne!(first.roots, second.roots);
    let bytes = first.to_bytes(prover.verifier()).unwrap();
    assert!(bytes.len() <= prover.verifier().payload_upper_bound().unwrap());
    // Geometry-only checks against the independent Python cost ledger.
    // These synthetic registrations are never used to verify a proof.
    let mut geometry = prover.verifier().clone();
    geometry.common.num_constants = 6;
    geometry.common.fri_params.degree_bits = 12;
    geometry.parameters = Parameters::size40(12);
    assert_eq!(geometry.payload_upper_bound().unwrap(), 37_980);
    geometry.common.fri_params.degree_bits = 13;
    geometry.parameters = Parameters::size40(13);
    assert_eq!(geometry.payload_upper_bound().unwrap(), 39_576);
    geometry.common.fri_params.degree_bits = 12;
    geometry.parameters.batching = Batching::Affine;
    geometry.parameters.queries = 15;
    geometry.parameters.folds = vec![3, 3];
    assert_eq!(
        geometry.parameters.degree_schedule(4096).unwrap(),
        vec![4136, 520, 68]
    );
    assert_eq!(geometry.payload_upper_bound().unwrap() + 269, 74_135);
    // Independently screened finite-bound profiles, with fixed columns in the key.
    geometry.parameters.fixed_columns = FixedColumns::Derived;
    geometry.parameters.queries = 13;
    geometry.parameters.folds = vec![4];
    assert_eq!(geometry.payload_upper_bound().unwrap() + 269, 52_453);
    geometry.common.fri_params.degree_bits = 13;
    geometry.parameters.folds = vec![4, 3];
    assert_eq!(geometry.payload_upper_bound().unwrap() + 269, 56_446);
    prover.verifier().verify_bytes(&bytes, &statement).unwrap();
    let decoded = Proof::from_bytes(&bytes, prover.verifier(), &statement).unwrap();
    assert_eq!(bytes, decoded.to_bytes(prover.verifier()).unwrap());
    eprintln!(
        "terminal test: mode={:?} rows={} constants={} openings={} packet_payload_bytes={}",
        prover.verifier().parameters.batching,
        prover.verifier().common.degree(),
        prover.verifier().common.num_constants,
        first.openings.len(),
        bytes.len()
    );
    for end in [0, 31, 107, bytes.len() / 2, bytes.len() - 1] {
        assert!(prover
            .verifier()
            .verify_bytes(&bytes[..end], &statement)
            .is_err());
    }
    let mut changed_bytes = bytes.clone();
    changed_bytes.push(0);
    assert!(prover
        .verifier()
        .verify_bytes(&changed_bytes, &statement)
        .is_err());
    let mut changed_bytes = bytes.clone();
    changed_bytes[107..115].fill(0xff);
    assert!(prover
        .verifier()
        .verify_bytes(&changed_bytes, &statement)
        .is_err());
    for index in [0, 32, 107, bytes.len() / 2, bytes.len() - 1] {
        let mut changed_bytes = bytes.clone();
        changed_bytes[index] ^= 1;
        assert!(prover
            .verifier()
            .verify_bytes(&changed_bytes, &statement)
            .is_err());
    }
    // Distinct accepting packets are a correctness check, not evidence of ZK.
    assert!(prover.verifier().verify(&first, &[F::ONE]).is_err());
    let mut changed = first.clone();
    changed.openings[0] += E::ONE;
    assert!(prover.verifier().verify(&changed, &statement).is_err());
    let mut changed = first.clone();
    changed.queries[0].initial.values[3][18] += F::ONE;
    assert!(prover.verifier().verify(&changed, &statement).is_err());
    let mut changed = first.clone();
    changed.queries[0].folds[0].values[0] += E::ONE;
    assert!(prover.verifier().verify(&changed, &statement).is_err());
    let mut changed = first.clone();
    changed.final_coefficients[0] += E::ONE;
    assert!(prover.verifier().verify(&changed, &statement).is_err());
    let mut changed = first.clone();
    changed.nonce[0] ^= 1;
    assert!(prover.verifier().verify(&changed, &statement).is_err());
    let mut changed = first.clone();
    changed.queries[0].initial.paths[1][0][0] ^= 1;
    assert!(prover.verifier().verify(&changed, &statement).is_err());
    let mut changed = first.clone();
    changed.work = u64::MAX;
    assert!(prover.verifier().verify(&changed, &statement).is_err());
    let mut wrong_registration = prover.verifier().clone();
    wrong_registration.registration_digest[0] ^= 1;
    assert!(wrong_registration.verify(&first, &statement).is_err());
}

#[test]
fn derived_powers_proves_and_rejects_tampering() {
    check_same_statement_and_rejects_tampering(Batching::Powers, FixedColumns::Derived);
}

#[test]
fn derived_affine_proves_and_rejects_tampering() {
    check_same_statement_and_rejects_tampering(Batching::Affine, FixedColumns::Derived);
}

#[test]
fn derived_fixed_rows_match_registered_fft_and_reject_changed_data() {
    let (merkle, _, _) = multiplication_circuit(Batching::Powers, FixedColumns::Merkle);
    let (derived, x, y) = multiplication_circuit(Batching::Powers, FixedColumns::Derived);
    assert_eq!(merkle.constants.as_ref(), derived.constants.as_ref());
    assert_ne!(
        merkle.verifier().registration_digest(),
        derived.verifier().registration_digest()
    );
    assert_eq!(derived.verifier().fixed_coefficient_bytes(), 41 * 1024 * 8);
    let indices = [3, 0, 3, (1024 << 3) - 1];
    let rows = derived.verifier().fixed_rows(&indices);
    for (&index, row) in indices.iter().zip(rows) {
        assert_eq!(row, merkle.constants_tree.as_ref().unwrap().row(index));
    }
    let mut witness = PartialWitness::new();
    witness.set_target(x, F::from_canonical_u64(6)).unwrap();
    witness.set_target(y, F::from_canonical_u64(7)).unwrap();
    let proof = derived.prove(witness).unwrap();
    let statement = [F::from_canonical_u64(42)];
    let packet = proof.to_bytes(derived.verifier()).unwrap();
    assert!(merkle.verifier().verify_bytes(&packet, &statement).is_err());
    let mut changed = proof.clone();
    changed.queries[0].initial.values[0][0] += F::ONE;
    assert!(derived.verifier().verify(&changed, &statement).is_err());
    assert!(changed.to_bytes(derived.verifier()).is_err());
    let mut changed = proof.clone();
    changed.queries[0].initial.paths[0].push([0; 25]);
    assert!(derived.verifier().verify(&changed, &statement).is_err());
    let mut changed_key = derived.verifier().clone();
    Arc::make_mut(changed_key.fixed_coefficients.as_mut().unwrap())[0].coeffs[0] += F::ONE;
    assert!(changed_key.verify_bytes(&packet, &statement).is_err());
}
