use anyhow::Result;

use super::{FriCombiner, FriConfig};
use crate::field::goldilocks_field::GoldilocksField as F;
use crate::field::types::Field;
use crate::fri::reduction_strategies::FriReductionStrategy;
use crate::gates::noop::NoopGate;
use crate::iop::witness::{PartialWitness, WitnessWrite};
use crate::plonk::circuit_builder::CircuitBuilder;
use crate::plonk::circuit_data::{CircuitConfig, VerifierCircuitData};
use crate::plonk::config::PoseidonGoldilocksConfig as C;
use crate::plonk::proof::{CompressedProofWithPublicInputs, ProofWithPublicInputs};
use crate::util::serialization::{Buffer, DefaultGateSerializer, Read, Write};

fn config() -> CircuitConfig {
    let mut config = CircuitConfig::standard_recursion_config();
    config.security_bits = 1;
    config.num_challenges = 3;
    config.fri_config.combiner = FriCombiner::Affine { batch_levels: 9 };
    config.fri_config.cap_height = 0;
    config.fri_config.num_query_rounds = 2;
    config.fri_config.proof_of_work_bits = 4;
    config.fri_config.reduction_strategy = FriReductionStrategy::Fixed(vec![2, 2]);
    config
}

#[test]
fn affine_config_encoding_preserves_powers_and_validates_degree_schedule(
) -> crate::util::serialization::IoResult<()> {
    let stock = CircuitConfig::standard_recursion_config().fri_config;
    let mut expected = Vec::new();
    expected.write_usize(stock.rate_bits)?;
    expected.write_usize(stock.cap_height)?;
    expected.write_usize(stock.num_query_rounds)?;
    expected.write_u32(stock.proof_of_work_bits)?;
    expected.write_fri_reduction_strategy(&stock.reduction_strategy)?;
    let mut encoded = Vec::new();
    encoded.write_fri_config(&stock)?;
    assert_eq!(encoded, expected);
    assert_eq!(Buffer::new(&encoded).read_fri_config()?, stock);

    let affine: FriConfig = config().fri_config;
    let mut encoded = Vec::new();
    encoded.write_fri_config(&affine)?;
    assert_eq!(Buffer::new(&encoded).read_fri_config()?, affine);
    let mut params = affine.fri_params(6, false);
    let degrees = params.degree_schedule();
    assert!(degrees[0] >= 64 + 9);
    for (&bits, pair) in params.reduction_arity_bits.iter().zip(degrees.windows(2)) {
        assert_eq!(pair[0] % (1 << bits), 0);
        assert_eq!(pair[1], (pair[0] >> bits) + bits);
    }
    assert_eq!(params.final_poly_len(), *degrees.last().unwrap());
    params.reduction_arity_bits.pop();
    assert!(!params.is_valid_affine_profile());
    let mut invalid = Vec::new();
    invalid.write_fri_params(&params)?;
    assert!(Buffer::new(&invalid).read_fri_params().is_err());
    Ok(())
}

#[test]
fn affine_plonk_native_compressed_and_recursive_roundtrip() -> Result<()> {
    let mut leaf_config = config();
    leaf_config.zero_knowledge = true;
    let mut builder = CircuitBuilder::<F, 2>::new(leaf_config);
    let a = builder.add_virtual_target();
    let b = builder.add_virtual_target();
    let product = builder.mul(a, b);
    builder.register_public_input(product);
    for _ in builder.num_gates()..64 {
        builder.add_gate(NoopGate, vec![]);
    }
    let data = builder.build::<C>();
    let mut witness = PartialWitness::new();
    witness.set_target(a, F::from_canonical_u64(6))?;
    witness.set_target(b, F::from_canonical_u64(7))?;
    let proof = data.prove(witness)?;
    data.verify(proof.clone())?;
    let raw = proof.to_bytes();
    let decoded = ProofWithPublicInputs::<F, C, 2>::from_bytes(raw, &data.common)?;
    data.verify(decoded)?;
    let compressed = proof
        .clone()
        .compress(&data.verifier_only.circuit_digest, &data.common)?;
    let encoded = compressed.to_bytes();
    let decoded = CompressedProofWithPublicInputs::<F, C, 2>::from_bytes(encoded, &data.common)?;
    assert_eq!(decoded, compressed);
    assert_eq!(
        decoded
            .clone()
            .decompress(&data.verifier_only.circuit_digest, &data.common)?,
        proof
    );
    data.verify_compressed(decoded)?;
    let verifier_bytes = data
        .verifier_data()
        .to_bytes(&DefaultGateSerializer)
        .map_err(|e| anyhow::anyhow!("verifier encoding: {e:?}"))?;
    let verifier =
        VerifierCircuitData::<F, C, 2>::from_bytes(verifier_bytes, &DefaultGateSerializer)
            .map_err(|e| anyhow::anyhow!("verifier decoding: {e:?}"))?;
    verifier.verify(proof.clone())?;

    let mut changed = proof.clone();
    changed.proof.opening_proof.final_poly.coeffs[0] +=
        <F as crate::field::extension::Extendable<2>>::Extension::ONE;
    assert!(data.verify(changed).is_err());

    let mut parent = CircuitBuilder::<F, 2>::new(config());
    let target = parent.add_virtual_proof_with_pis(&data.common);
    let key = parent.constant_verifier_data(&data.verifier_only);
    parent.verify_proof::<C>(&target, &key, &data.common);
    parent.register_public_inputs(&target.public_inputs);
    let parent_data = parent.build::<C>();
    let mut parent_witness = PartialWitness::new();
    parent_witness.set_proof_with_pis_target(&target, &proof)?;
    let parent_proof = parent_data.prove(parent_witness)?;
    assert_eq!(parent_proof.public_inputs, proof.public_inputs);
    parent_data.verify(parent_proof.clone())?;
    parent_data.verify_compressed(parent_proof.compress(
        &parent_data.verifier_only.circuit_digest,
        &parent_data.common,
    )?)?;
    Ok(())
}
