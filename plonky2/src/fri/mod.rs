//! Fast Reed-Solomon IOP (FRI) protocol.
//!
//! It provides both a native implementation and an in-circuit version
//! of the FRI verifier for recursive proof composition.

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

use plonky2_field::extension::Extendable;
use serde::Serialize;

use crate::fri::reduction_strategies::FriReductionStrategy;
use crate::hash::hash_types::RichField;
use crate::iop::challenger::{Challenger, RecursiveChallenger};
use crate::plonk::circuit_builder::CircuitBuilder;
use crate::plonk::config::{AlgebraicHasher, Hasher};

pub(crate) mod affine;
mod challenges;
pub mod oracle;
pub mod proof;
pub mod prover;
pub mod recursive_verifier;
pub mod reduction_strategies;
pub mod structure;
pub(crate) mod validate_shape;
pub mod verifier;
pub mod witness_util;

#[cfg(test)]
mod affine_integration_tests;

/// Registered generator for the opening batch and the FRI folds.
#[derive(Debug, Clone, Copy, Default, Eq, PartialEq, Serialize)]
pub enum FriCombiner {
    #[default]
    Powers,
    /// Pairwise affine reduction of a zero-padded divided-difference batch.
    Affine { batch_levels: usize },
}

/// A configuration for the FRI protocol.
#[derive(Debug, Clone, Eq, PartialEq, Serialize)]
pub struct FriConfig {
    pub combiner: FriCombiner,
    /// `rate = 2^{-rate_bits}`.
    pub rate_bits: usize,

    /// Height of Merkle tree caps.
    pub cap_height: usize,

    /// Number of bits used for grinding.
    pub proof_of_work_bits: u32,

    /// The reduction strategy to be applied at each layer during the commit phase.
    pub reduction_strategy: FriReductionStrategy,

    /// Number of query rounds to perform.
    pub num_query_rounds: usize,
}

impl FriConfig {
    pub const fn affine_batch_levels(&self) -> Option<usize> {
        match self.combiner {
            FriCombiner::Powers => None,
            FriCombiner::Affine { batch_levels } => Some(batch_levels),
        }
    }

    fn affine_reduction_arities(&self, mut degree_bits: usize) -> Option<Vec<usize>> {
        match &self.reduction_strategy {
            FriReductionStrategy::Fixed(arities) => Some(arities.clone()),
            FriReductionStrategy::ConstantArityBits(bits, final_bits) => {
                if !(1..=6).contains(bits) {
                    return None;
                }
                let mut arities = Vec::new();
                while degree_bits > *final_bits {
                    let next = degree_bits.checked_sub(*bits)?;
                    if next.checked_add(self.rate_bits)? < self.cap_height {
                        break;
                    }
                    arities.push(*bits);
                    degree_bits = next;
                }
                Some(arities)
            }
            // The powers-oriented size optimizer does not account for affine
            // degree expansion. Select an explicit or constant-arity schedule.
            FriReductionStrategy::MinSize(_) => None,
        }
    }

    pub fn rate(&self) -> f64 {
        1.0 / ((1 << self.rate_bits) as f64)
    }

    pub(crate) fn checked_affine_fri_params(
        &self,
        degree_bits: usize,
        hiding: bool,
    ) -> Option<FriParams> {
        self.affine_batch_levels()?;
        let params = FriParams {
            config: self.clone(),
            hiding,
            degree_bits,
            reduction_arity_bits: self.affine_reduction_arities(degree_bits)?,
        };
        params.checked_degree_schedule()?;
        Some(params)
    }

    pub fn fri_params(&self, degree_bits: usize, hiding: bool) -> FriParams {
        if self.affine_batch_levels().is_some() {
            return self
                .checked_affine_fri_params(degree_bits, hiding)
                .expect("Invalid affine FRI schedule");
        }
        FriParams {
            config: self.clone(),
            hiding,
            degree_bits,
            reduction_arity_bits: self.reduction_strategy.reduction_arity_bits(
                degree_bits,
                self.rate_bits,
                self.cap_height,
                self.num_query_rounds,
            ),
        }
    }

    pub const fn num_cap_elements(&self) -> usize {
        1 << self.cap_height
    }

    /// Observe the FRI configuration parameters.
    pub fn observe<F: RichField, H: Hasher<F>>(&self, challenger: &mut Challenger<F, H>) {
        if let Some(levels) = self.affine_batch_levels() {
            challenger.observe_element(F::from_canonical_u64(0x4146_4652_4930_3031));
            challenger.observe_element(F::from_canonical_usize(levels));
        }
        challenger.observe_element(F::from_canonical_usize(self.rate_bits));
        challenger.observe_element(F::from_canonical_usize(self.cap_height));
        challenger.observe_element(F::from_canonical_u32(self.proof_of_work_bits));
        challenger.observe_elements(&self.reduction_strategy.serialize());
        challenger.observe_element(F::from_canonical_usize(self.num_query_rounds));
    }

    /// Observe the FRI configuration parameters for the recursive verifier.
    pub fn observe_target<F, H, const D: usize>(
        &self,
        builder: &mut CircuitBuilder<F, D>,
        challenger: &mut RecursiveChallenger<F, H, D>,
    ) where
        F: RichField + Extendable<D>,
        H: AlgebraicHasher<F>,
    {
        if let Some(levels) = self.affine_batch_levels() {
            challenger
                .observe_element(builder.constant(F::from_canonical_u64(0x4146_4652_4930_3031)));
            challenger.observe_element(builder.constant(F::from_canonical_usize(levels)));
        }
        challenger.observe_element(builder.constant(F::from_canonical_usize(self.rate_bits)));
        challenger.observe_element(builder.constant(F::from_canonical_usize(self.cap_height)));
        challenger
            .observe_element(builder.constant(F::from_canonical_u32(self.proof_of_work_bits)));
        challenger.observe_elements(&builder.constants(&self.reduction_strategy.serialize()));
        challenger
            .observe_element(builder.constant(F::from_canonical_usize(self.num_query_rounds)));
    }
}

/// FRI parameters, including generated parameters which are specific to an instance size, in
/// contrast to `FriConfig` which is user-specified and independent of instance size.
#[derive(Debug, Clone, Eq, PartialEq, Serialize)]
pub struct FriParams {
    /// User-specified FRI configuration.
    pub config: FriConfig,

    /// Whether to use a hiding variant of Merkle trees (where random salts are added to leaves).
    pub hiding: bool,

    /// The degree of the purported codeword, measured in bits.
    pub degree_bits: usize,

    /// The arity of each FRI reduction step, expressed as the log2 of the actual arity.
    /// For example, `[3, 2, 1]` would describe a FRI reduction tree with 8-to-1 reduction, then
    /// a 4-to-1 reduction, then a 2-to-1 reduction. After these reductions, the reduced polynomial
    /// is sent directly.
    pub reduction_arity_bits: Vec<usize>,
}

impl FriParams {
    pub fn is_valid_affine_profile(&self) -> bool {
        if self.config.affine_batch_levels().is_none() {
            return true;
        }
        self.checked_degree_schedule().is_some()
            && self
                .config
                .affine_reduction_arities(self.degree_bits)
                .is_some_and(|arities| arities == self.reduction_arity_bits)
    }

    /// Strict degree bounds for the batched word and each committed reduction.
    /// The affine batch uses the conservative raw bound n plus one per level;
    /// there is no asymmetric masking level in the inner protocol.
    pub fn checked_degree_schedule(&self) -> Option<Vec<usize>> {
        let n = 1usize.checked_shl(u32::try_from(self.degree_bits).ok()?)?;
        let lde_bits = self.degree_bits.checked_add(self.config.rate_bits)?;
        let mut domain = 1usize.checked_shl(u32::try_from(lde_bits).ok()?)?;
        let mut degree = n;
        if let Some(levels) = self.config.affine_batch_levels() {
            if !(1..=16).contains(&levels)
                || self.config.num_query_rounds == 0
                || self.config.cap_height > lde_bits
                || self.reduction_arity_bits.is_empty()
                || self
                    .reduction_arity_bits
                    .iter()
                    .any(|b| !(1..=6).contains(b))
            {
                return None;
            }
            let mut product = 1usize;
            let mut shift = 0usize;
            for &bits in &self.reduction_arity_bits {
                product = product.checked_mul(1 << bits)?;
                shift = shift.checked_add(bits.checked_mul(product)?)?;
            }
            let minimum = n.checked_add(levels)?;
            let remainder = (minimum % product).checked_add(shift % product)? % product;
            degree = minimum.checked_add((product - remainder) % product)?;
        }
        let mut schedule = Vec::with_capacity(self.reduction_arity_bits.len() + 1);
        if degree >= domain && self.config.affine_batch_levels().is_some() {
            return None;
        }
        schedule.push(degree);
        for &bits in &self.reduction_arity_bits {
            let arity = 1usize.checked_shl(u32::try_from(bits).ok()?)?;
            if bits == 0 || degree % arity != 0 || domain < arity {
                return None;
            }
            degree /= arity;
            domain /= arity;
            if self.config.affine_batch_levels().is_some() {
                degree = degree.checked_add(bits)?;
                if degree >= domain || self.config.cap_height > domain.trailing_zeros() as usize {
                    return None;
                }
            }
            schedule.push(degree);
        }
        Some(schedule)
    }

    pub fn degree_schedule(&self) -> Vec<usize> {
        self.checked_degree_schedule()
            .expect("Invalid registered FRI degree schedule")
    }

    pub fn total_arities(&self) -> usize {
        self.reduction_arity_bits.iter().sum()
    }

    pub(crate) fn max_arity_bits(&self) -> Option<usize> {
        self.reduction_arity_bits.iter().copied().max()
    }

    pub const fn lde_bits(&self) -> usize {
        self.degree_bits + self.config.rate_bits
    }

    pub const fn lde_size(&self) -> usize {
        1 << self.lde_bits()
    }

    pub fn final_poly_bits(&self) -> usize {
        assert!(
            self.config.affine_batch_levels().is_none(),
            "Affine final length is not a power of two"
        );
        self.degree_bits - self.total_arities()
    }

    pub fn final_poly_len(&self) -> usize {
        if self.config.affine_batch_levels().is_some() {
            *self.degree_schedule().last().unwrap()
        } else {
            1 << self.final_poly_bits()
        }
    }

    pub fn observe<F: RichField, H: Hasher<F>>(&self, challenger: &mut Challenger<F, H>) {
        self.config.observe(challenger);

        challenger.observe_element(F::from_bool(self.hiding));
        challenger.observe_element(F::from_canonical_usize(self.degree_bits));
        challenger.observe_elements(
            &self
                .reduction_arity_bits
                .iter()
                .map(|&e| F::from_canonical_usize(e))
                .collect::<Vec<_>>(),
        );
        if self.config.affine_batch_levels().is_some() {
            let degrees = self.degree_schedule();
            challenger.observe_element(F::from_canonical_usize(degrees.len()));
            for degree in degrees {
                challenger.observe_element(F::from_canonical_usize(degree));
            }
        }
    }

    pub fn observe_target<F, H, const D: usize>(
        &self,
        builder: &mut CircuitBuilder<F, D>,
        challenger: &mut RecursiveChallenger<F, H, D>,
    ) where
        F: RichField + Extendable<D>,
        H: AlgebraicHasher<F>,
    {
        self.config.observe_target(builder, challenger);

        challenger.observe_element(builder.constant(F::from_bool(self.hiding)));
        challenger.observe_element(builder.constant(F::from_canonical_usize(self.degree_bits)));
        challenger.observe_elements(
            &builder.constants(
                &self
                    .reduction_arity_bits
                    .iter()
                    .map(|&e| F::from_canonical_usize(e))
                    .collect::<Vec<_>>(),
            ),
        );
        if self.config.affine_batch_levels().is_some() {
            let degrees = self.degree_schedule();
            challenger.observe_element(builder.constant(F::from_canonical_usize(degrees.len())));
            for degree in degrees {
                challenger.observe_element(builder.constant(F::from_canonical_usize(degree)));
            }
        }
    }
}
