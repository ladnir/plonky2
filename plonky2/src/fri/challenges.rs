#[cfg(not(feature = "std"))]
use alloc::{vec, vec::Vec};

use crate::field::extension::Extendable;
use crate::field::polynomial::PolynomialCoeffs;
use crate::field::types::Field;
use crate::fri::proof::{AffineFriChallenges, FriChallenges, FriChallengesTarget};
use crate::fri::structure::{FriOpenings, FriOpeningsTarget};
use crate::fri::{FriConfig, FriParams};
use crate::gadgets::polynomial::PolynomialCoeffsExtTarget;
use crate::hash::hash_types::{MerkleCapTarget, RichField, NUM_HASH_OUT_ELTS};
use crate::hash::merkle_tree::MerkleCap;
use crate::iop::challenger::{Challenger, RecursiveChallenger};
use crate::iop::ext_target::ExtensionTarget;
use crate::iop::target::Target;
use crate::plonk::circuit_builder::CircuitBuilder;
use crate::plonk::config::{AlgebraicHasher, GenericConfig, Hasher};

impl<F: RichField, H: Hasher<F>> Challenger<F, H> {
    pub fn affine_fri_levels<const D: usize>(&mut self, count: usize) -> Vec<[F::Extension; 3]>
    where
        F: Extendable<D>,
    {
        (0..count)
            .map(|_| core::array::from_fn(|_| self.get_extension_challenge::<D>()))
            .collect()
    }

    pub fn observe_openings<const D: usize>(&mut self, openings: &FriOpenings<F, D>)
    where
        F: RichField + Extendable<D>,
    {
        for v in &openings.batches {
            self.observe_extension_elements(&v.values);
        }
    }

    pub fn fri_challenges<C: GenericConfig<D, F = F>, const D: usize>(
        &mut self,
        commit_phase_merkle_caps: &[MerkleCap<F, C::Hasher>],
        final_poly: &PolynomialCoeffs<F::Extension>,
        pow_witness: F,
        degree_bits: usize,
        config: &FriConfig,
        final_poly_coeff_len: Option<usize>,
        max_num_query_steps: Option<usize>,
    ) -> FriChallenges<F, D>
    where
        F: RichField + Extendable<D>,
    {
        let num_fri_queries = config.num_query_rounds;
        let lde_size = 1 << (degree_bits + config.rate_bits);
        let (fri_alpha, fri_betas, affine) = if let Some(levels) = config.affine_batch_levels() {
            assert!(
                final_poly_coeff_len.is_none() && max_num_query_steps.is_none(),
                "affine FRI requires a fixed proof shape"
            );
            let params = config.fri_params(degree_bits, false);
            assert_eq!(
                commit_phase_merkle_caps.len(),
                params.reduction_arity_bits.len()
            );
            assert_eq!(final_poly.coeffs.len(), params.final_poly_len());
            let batch = self.affine_fri_levels::<D>(levels);
            let folds = commit_phase_merkle_caps
                .iter()
                .zip(&params.reduction_arity_bits)
                .map(|(cap, &bits)| {
                    self.observe_cap::<C::Hasher>(cap);
                    self.affine_fri_levels::<D>(bits)
                })
                .collect();
            (
                F::Extension::ZERO,
                vec![F::Extension::ZERO; commit_phase_merkle_caps.len()],
                Some(AffineFriChallenges { batch, folds }),
            )
        } else {
            let alpha = self.get_extension_challenge::<D>();
            let betas = commit_phase_merkle_caps
                .iter()
                .map(|cap| {
                    self.observe_cap::<C::Hasher>(cap);
                    self.get_extension_challenge::<D>()
                })
                .collect();
            (alpha, betas, None)
        };

        // When this proof was generated in a circuit with a different number of query steps,
        // the challenger needs to observe the additional hash caps.
        if let Some(step_count) = max_num_query_steps {
            let cap_len = (1 << config.cap_height) * NUM_HASH_OUT_ELTS;
            let zero_cap = vec![F::ZERO; cap_len];
            for _ in commit_phase_merkle_caps.len()..step_count {
                self.observe_elements(&zero_cap);
                self.get_extension_challenge::<D>();
            }
        }

        self.observe_extension_elements(&final_poly.coeffs);
        // When this proof was generated in a circuit with a different final polynomial length,
        // the challenger needs to observe the full length of the final polynomial.
        if let Some(len) = final_poly_coeff_len {
            let current_len = final_poly.coeffs.len();
            for _ in current_len..len {
                self.observe_extension_element(&F::Extension::ZERO);
            }
        }

        self.observe_element(pow_witness);
        let fri_pow_response = self.get_challenge();

        let fri_query_indices = (0..num_fri_queries)
            .map(|_| self.get_challenge().to_canonical_u64() as usize % lde_size)
            .collect();

        FriChallenges {
            fri_alpha,
            fri_betas,
            affine,
            fri_pow_response,
            fri_query_indices,
        }
    }
}

impl<F: RichField + Extendable<D>, H: AlgebraicHasher<F>, const D: usize>
    RecursiveChallenger<F, H, D>
{
    pub fn observe_openings(&mut self, openings: &FriOpeningsTarget<D>) {
        for v in &openings.batches {
            self.observe_extension_elements(&v.values);
        }
    }

    pub fn fri_challenges(
        &mut self,
        builder: &mut CircuitBuilder<F, D>,
        commit_phase_merkle_caps: &[MerkleCapTarget],
        final_poly: &PolynomialCoeffsExtTarget<D>,
        pow_witness: Target,
        inner_fri_config: &FriConfig,
    ) -> FriChallengesTarget<D> {
        assert!(
            inner_fri_config.affine_batch_levels().is_none(),
            "affine FRI requires registered fixed-degree parameters"
        );
        self.fri_challenges_with_shape(
            builder,
            commit_phase_merkle_caps,
            final_poly,
            pow_witness,
            inner_fri_config,
            None,
        )
    }

    pub(crate) fn fri_challenges_fixed(
        &mut self,
        builder: &mut CircuitBuilder<F, D>,
        commit_phase_merkle_caps: &[MerkleCapTarget],
        final_poly: &PolynomialCoeffsExtTarget<D>,
        pow_witness: Target,
        params: &FriParams,
    ) -> FriChallengesTarget<D> {
        let affine_shape = params.config.affine_batch_levels().map(|levels| {
            assert_eq!(
                commit_phase_merkle_caps.len(),
                params.reduction_arity_bits.len()
            );
            assert_eq!(final_poly.0.len(), params.final_poly_len());
            (levels, params.reduction_arity_bits.as_slice())
        });
        self.fri_challenges_with_shape(
            builder,
            commit_phase_merkle_caps,
            final_poly,
            pow_witness,
            &params.config,
            affine_shape,
        )
    }

    fn affine_fri_levels(
        &mut self,
        builder: &mut CircuitBuilder<F, D>,
        count: usize,
    ) -> Vec<[ExtensionTarget<D>; 3]> {
        (0..count)
            .map(|_| core::array::from_fn(|_| self.get_extension_challenge(builder)))
            .collect()
    }

    fn fri_challenges_with_shape(
        &mut self,
        builder: &mut CircuitBuilder<F, D>,
        commit_phase_merkle_caps: &[MerkleCapTarget],
        final_poly: &PolynomialCoeffsExtTarget<D>,
        pow_witness: Target,
        inner_fri_config: &FriConfig,
        affine_shape: Option<(usize, &[usize])>,
    ) -> FriChallengesTarget<D> {
        let num_fri_queries = inner_fri_config.num_query_rounds;
        let (fri_alpha, fri_betas, affine) = if let Some((levels, arities)) = affine_shape {
            let batch = self.affine_fri_levels(builder, levels);
            let folds = commit_phase_merkle_caps
                .iter()
                .zip(arities)
                .map(|(cap, &bits)| {
                    self.observe_cap(cap);
                    self.affine_fri_levels(builder, bits)
                })
                .collect();
            let zero = builder.zero_extension();
            (
                zero,
                vec![zero; commit_phase_merkle_caps.len()],
                Some(AffineFriChallenges { batch, folds }),
            )
        } else {
            let alpha = self.get_extension_challenge(builder);
            let betas = commit_phase_merkle_caps
                .iter()
                .map(|cap| {
                    self.observe_cap(cap);
                    self.get_extension_challenge(builder)
                })
                .collect();
            (alpha, betas, None)
        };

        self.observe_extension_elements(&final_poly.0);

        self.observe_element(pow_witness);
        let fri_pow_response = self.get_challenge(builder);

        let fri_query_indices = (0..num_fri_queries)
            .map(|_| self.get_challenge(builder))
            .collect();

        FriChallengesTarget {
            fri_alpha,
            fri_betas,
            affine,
            fri_pow_response,
            fri_query_indices,
        }
    }
}
