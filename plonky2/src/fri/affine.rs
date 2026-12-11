//! Native affine reduction for FRI over the stock divided differences.

#[cfg(not(feature = "std"))]
use alloc::{vec, vec::Vec};

use anyhow::{ensure, Context, Result};

use crate::field::extension::{Extendable, FieldExtension};
use crate::field::polynomial::{PolynomialCoeffs, PolynomialValues};
use crate::field::types::Field;
use crate::fri::oracle::SALT_SIZE;
use crate::fri::proof::FriInitialTreeProof;
use crate::fri::structure::{FriInstanceInfo, FriOpenings};
use crate::fri::FriParams;
use crate::hash::hash_types::RichField;
use crate::plonk::config::GenericConfig;
use crate::util::{log2_strict, reverse_bits, reverse_index_bits_in_place};

fn reduce_values<E: Field>(mut words: &mut [E], x: E, levels: &[[E; 3]]) -> E {
    assert!(words.len() <= 1 << levels.len());
    if words.is_empty() {
        return E::ZERO;
    }
    for &[theta, u, nu] in levels {
        let a = u + nu * x;
        let b = E::ONE + theta * a;
        let pairs = words.len() / 2;
        for i in 0..pairs {
            words[i] = a * words[2 * i] + b * words[2 * i + 1];
        }
        let singleton = words.len() % 2;
        if singleton != 0 {
            words[pairs] = a * words[2 * pairs];
        }
        words = &mut words[..pairs + singleton];
    }
    words[0]
}

fn combine_polynomials<E: Field>(
    mut left: Vec<E>,
    mut right: Vec<E>,
    [theta, u, nu]: [E; 3],
) -> Vec<E> {
    if left.is_empty() && right.is_empty() {
        return right;
    }
    let len = left.len().max(right.len());
    if right.is_empty() {
        let mut previous = E::ZERO;
        for f in &mut left {
            let next = nu * *f;
            *f = u * *f + previous;
            previous = next;
        }
        left.push(previous);
        return left;
    }
    left.resize(len, E::ZERO);
    right.resize(len, E::ZERO);
    let mut previous = E::ZERO;
    for (f, g) in left.into_iter().zip(&mut right) {
        let mixed = f + theta * *g;
        *g += u * mixed + nu * previous;
        previous = mixed;
    }
    right.push(nu * previous);
    right
}

/// Keep one pending left word per level while consuming words in order.
fn reduce_polynomials<E: Field>(
    mut words: impl Iterator<Item = Vec<E>>,
    levels: &[[E; 3]],
) -> PolynomialCoeffs<E> {
    let capacity = 1 << levels.len();
    let mut pending: Vec<Option<Vec<E>>> = (0..=levels.len()).map(|_| None).collect();
    for _ in 0..capacity {
        let mut word = words.next().unwrap_or_default();
        for (level, slot) in pending.iter_mut().enumerate() {
            match slot.take() {
                Some(left) => word = combine_polynomials(left, word, levels[level]),
                None => {
                    *slot = Some(word);
                    break;
                }
            }
        }
    }
    assert!(words.next().is_none(), "affine FRI batch capacity");
    PolynomialCoeffs::new(pending[levels.len()].take().unwrap())
}

fn divided_difference<F: Field + Extendable<D>, const D: usize>(
    poly: &PolynomialCoeffs<F>,
    z: F::Extension,
) -> Vec<F::Extension> {
    let mut quotient = vec![F::Extension::ZERO; poly.len().saturating_sub(1)];
    let mut carry = F::Extension::ZERO;
    for (dst, &coefficient) in quotient.iter_mut().zip(poly.coeffs.iter().skip(1)).rev() {
        carry = F::Extension::from_basefield(coefficient) + z * carry;
        *dst = carry;
    }
    quotient
}

pub(crate) fn batch_polynomial<'a, F: Field + Extendable<D>, const D: usize>(
    words: impl Iterator<Item = (&'a PolynomialCoeffs<F>, F::Extension)>,
    levels: &[[F::Extension; 3]],
) -> PolynomialCoeffs<F::Extension> {
    let differences = words.map(|(poly, z)| divided_difference::<F, D>(poly, z));
    reduce_polynomials(differences, levels)
}

pub(crate) fn evaluate_on_domain<E: Field>(
    polynomial: &PolynomialCoeffs<E>,
    size: usize,
    shift: E,
) -> PolynomialValues<E> {
    assert!(size.is_power_of_two() && polynomial.len() != 0 && polynomial.len() <= size);
    let mut shifted = vec![E::ZERO; size];
    for ((dst, &coefficient), power) in shifted
        .iter_mut()
        .zip(&polynomial.coeffs)
        .zip(shift.powers())
    {
        *dst = coefficient * power;
    }
    let zero_factor = log2_strict(size) - log2_strict(polynomial.len().next_power_of_two());
    PolynomialCoeffs::new(shifted).fft_with_options(Some(zero_factor), None)
}

pub(crate) fn fold_polynomial<E: Field>(
    parent: PolynomialCoeffs<E>,
    levels: &[[E; 3]],
) -> PolynomialCoeffs<E> {
    let arity = 1 << levels.len();
    assert_eq!(
        parent.len() % arity,
        0,
        "affine FRI parent coefficient count"
    );
    let residues = (0..arity).map(|offset| {
        parent.coeffs[offset..]
            .iter()
            .step_by(arity)
            .copied()
            .collect()
    });
    reduce_polynomials(residues, levels)
}

/// Reconstruct the affine combination from authenticated initial oracle values.
pub(crate) fn combine_initial<
    F: RichField + Extendable<D>,
    C: GenericConfig<D, F = F>,
    const D: usize,
>(
    instance: &FriInstanceInfo<F, D>,
    initial_proof: &FriInitialTreeProof<F, C::Hasher>,
    openings: &FriOpenings<F, D>,
    subgroup_x: F,
    levels: &[[F::Extension; 3]],
    params: &FriParams,
) -> Result<F::Extension> {
    ensure!(
        instance.batches.len() == openings.batches.len(),
        "affine FRI opening batch count"
    );
    ensure!(
        instance.oracles.len() == initial_proof.evals_proofs.len(),
        "affine FRI oracle count"
    );
    for (oracle, (values, _)) in instance.oracles.iter().zip(&initial_proof.evals_proofs) {
        let salt = if params.hiding && oracle.blinding {
            SALT_SIZE
        } else {
            0
        };
        ensure!(
            values.len() == oracle.num_polys + salt,
            "affine FRI oracle width"
        );
    }
    let count = instance
        .batches
        .iter()
        .map(|batch| batch.polynomials.len())
        .sum();
    ensure!(
        count
            <= 1usize
                .checked_shl(levels.len() as u32)
                .context("affine FRI batch capacity overflow")?,
        "affine FRI batch capacity"
    );
    let x = F::Extension::from_basefield(subgroup_x);
    let mut words = Vec::with_capacity(count);
    for (batch, claims) in instance.batches.iter().zip(&openings.batches) {
        ensure!(
            batch.polynomials.len() == claims.values.len(),
            "affine FRI claim count"
        );
        if batch.polynomials.is_empty() {
            continue;
        }
        let inverse = (x - batch.point)
            .try_inverse()
            .context("affine FRI opening point in queried domain")?;
        for (poly, &opening) in batch.polynomials.iter().zip(&claims.values) {
            let oracle = instance
                .oracles
                .get(poly.oracle_index)
                .context("invalid affine FRI oracle index")?;
            ensure!(
                poly.polynomial_index < oracle.num_polys,
                "invalid affine FRI polynomial index"
            );
            let eval = initial_proof.evals_proofs[poly.oracle_index].0[poly.polynomial_index];
            words.push((F::Extension::from_basefield(eval) - opening) * inverse);
        }
    }
    Ok(reduce_values(&mut words, x, levels))
}

/// Compute the next FRI evaluation from a complete, bit-reversed parent fiber.
pub(crate) fn compute_evaluation<F: Field + Extendable<D>, const D: usize>(
    x: F,
    within: usize,
    bits: usize,
    evals: &[F::Extension],
    levels: &[[F::Extension; 3]],
) -> F::Extension {
    let arity = 1 << bits;
    assert_eq!(levels.len(), bits);
    assert_eq!(evals.len(), arity);
    assert!(within < arity);
    let generator = F::primitive_root_of_unity(bits);
    let start = x * generator.exp_u64((arity - reverse_bits(within, bits)) as u64);
    let mut natural_order = evals.to_vec();
    reverse_index_bits_in_place(&mut natural_order);
    let mut coefficients = PolynomialValues::new(natural_order)
        .coset_ifft(F::Extension::from_basefield(start))
        .coeffs;
    let child = F::Extension::from_basefield(x.exp_power_of_2(bits));
    reduce_values(&mut coefficients, child, levels)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::extension::quadratic::QuadraticExtension;
    use crate::field::goldilocks_field::GoldilocksField as F;
    use crate::fri::reduction_strategies::FriReductionStrategy;
    use crate::fri::structure::{FriBatchInfo, FriOpeningBatch, FriOracleInfo, FriPolynomialInfo};
    use crate::fri::FriCombiner;
    use crate::hash::merkle_proofs::MerkleProof;
    use crate::plonk::circuit_data::CircuitConfig;
    use crate::plonk::config::PoseidonGoldilocksConfig;

    type E = QuadraticExtension<F>;

    fn extension(i: usize) -> E {
        QuadraticExtension([F::from_canonical_usize(i), F::from_canonical_usize(i + 1)])
    }

    fn levels() -> [[E; 3]; 2] {
        [
            [extension(2), extension(3), extension(4)],
            [extension(5), extension(6), extension(7)],
        ]
    }

    #[test]
    fn divided_difference_batch_matches_authenticated_values() {
        let polys: Vec<_> = (0..2)
            .map(|i| {
                PolynomialCoeffs::new(
                    (0..4)
                        .map(|j| F::from_canonical_usize(1 + i + 2 * j))
                        .collect(),
                )
            })
            .collect();
        let x = F::from_canonical_u64(17);
        let z = F::from_canonical_u64(19);
        let points = [E::from(z), extension(10)];
        let batch = batch_polynomial::<F, 2>(
            [
                (&polys[0], points[0]),
                (&polys[1], points[0]),
                (&polys[0], points[1]),
            ]
            .into_iter(),
            &levels(),
        );
        let instance = FriInstanceInfo {
            oracles: vec![FriOracleInfo {
                num_polys: 2,
                blinding: true,
            }],
            batches: points
                .into_iter()
                .zip([2, 1])
                .map(|(point, count)| FriBatchInfo {
                    point,
                    polynomials: FriPolynomialInfo::from_range(0, 0..count),
                })
                .collect(),
        };
        let mut openings = FriOpenings {
            batches: points
                .into_iter()
                .zip([2, 1])
                .map(|(point, count)| FriOpeningBatch {
                    values: polys[..count]
                        .iter()
                        .map(|poly| poly.to_extension::<2>().eval(point))
                        .collect(),
                })
                .collect(),
        };
        let mut values: Vec<_> = polys.iter().map(|poly| poly.eval(x)).collect();
        values.extend([F::ONE; SALT_SIZE]);
        let initial = FriInitialTreeProof {
            evals_proofs: vec![(values, MerkleProof { siblings: vec![] })],
        };
        let mut config = CircuitConfig::standard_recursion_config().fri_config;
        config.combiner = FriCombiner::Affine { batch_levels: 2 };
        config.reduction_strategy = FriReductionStrategy::Fixed(vec![2]);
        let params = config.fri_params(4, true);
        let verify = |opening_claims: &FriOpenings<F, 2>, point| {
            combine_initial::<F, PoseidonGoldilocksConfig, 2>(
                &instance,
                &initial,
                opening_claims,
                point,
                &levels(),
                &params,
            )
        };
        assert_eq!(verify(&openings, x).unwrap(), batch.eval(E::from(x)));
        assert!(verify(&openings, z).is_err());
        openings.batches[1].values.clear();
        assert!(verify(&openings, x).is_err());
    }

    #[test]
    fn affine_fold_matches_interpolated_bit_reversed_fibers() {
        let domain: usize = 64;
        let bits = 2;
        let arity = 1 << bits;
        let levels = levels();
        let parent = PolynomialCoeffs::new((0..20).map(extension).collect());
        let shift = F::coset_shift();
        let log_size = log2_strict(domain);
        let generator = F::primitive_root_of_unity(log_size);
        let coset = evaluate_on_domain(&parent, domain, E::from(shift));
        let folded = fold_polynomial(parent, &levels);
        assert_eq!(folded.len(), 7);
        for block in 0..domain / arity {
            let evals: Vec<_> = (0..arity)
                .map(|slot| coset.values[reverse_bits(block * arity + slot, log_size)])
                .collect();
            for slot in 0..arity {
                let index = block * arity + slot;
                let x = shift * generator.exp_u64(reverse_bits(index, log_size) as u64);
                assert_eq!(
                    compute_evaluation::<F, 2>(x, slot, bits, &evals, &levels),
                    folded.eval(E::from(x.exp_power_of_2(bits))),
                );
            }
        }
    }
}
