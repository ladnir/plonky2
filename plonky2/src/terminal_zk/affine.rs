use anyhow::{anyhow, ensure, Result};

use super::{reverse_bits, E, F};
use crate::field::extension::quadratic::QuadraticExtension;
use crate::field::polynomial::{PolynomialCoeffs, PolynomialValues};
use crate::field::types::Field;

const INITIAL_LEVELS: usize = 9;
const INITIAL_WORDS: usize = 1 << INITIAL_LEVELS;

pub(super) fn degree_schedule(n: usize, folds: &[usize]) -> Result<Vec<usize>> {
    ensure!(
        !folds.is_empty() && folds.iter().all(|&bits| (1..=6).contains(&bits)),
        "invalid affine fold schedule"
    );
    let overflow = || anyhow!("affine degree schedule overflow");
    let mut product = 1usize;
    let mut shift = 0usize;
    for &bits in folds {
        product = product.checked_mul(1 << bits).ok_or_else(overflow)?;
        shift = shift
            .checked_add(bits.checked_mul(product).ok_or_else(overflow)?)
            .ok_or_else(overflow)?;
    }
    let minimum = n.checked_add(INITIAL_LEVELS + 1).ok_or_else(overflow)?;
    // Working backward, d_i = arity_i * (d_{i+1} - bits_i).
    let remainder = (minimum % product + shift % product) % product;
    let initial = minimum
        .checked_add((product - remainder) % product)
        .ok_or_else(overflow)?;
    let mut degrees = Vec::with_capacity(folds.len() + 1);
    degrees.push(initial);
    for &bits in folds {
        let arity = 1 << bits;
        let degree = degrees[degrees.len() - 1];
        debug_assert_eq!(degree % arity, 0);
        degrees.push(degree / arity + bits);
    }
    Ok(degrees)
}

#[inline(always)]
fn combine_value(f: E, g: E, theta: E, affine: E) -> E {
    g + affine * (f + theta * g)
}

fn reduce_values(mut words: &mut [E], x: E, levels: &[[E; 3]]) -> E {
    debug_assert_eq!(words.len(), 1 << levels.len());
    for &[theta, u, nu] in levels {
        let affine = u + nu * x;
        let pairs = words.len() / 2;
        for i in 0..pairs {
            words[i] = combine_value(words[2 * i], words[2 * i + 1], theta, affine);
        }
        words = &mut words[..pairs];
    }
    words[0]
}

fn combine_polynomials(mut f: Vec<E>, mut g: Vec<E>, [theta, u, nu]: [E; 3]) -> Vec<E> {
    if f.is_empty() && g.is_empty() {
        return g;
    }
    let len = f.len().max(g.len());
    f.resize(len, E::ZERO);
    g.resize(len, E::ZERO);
    let mut previous = E::ZERO;
    for (left, right) in f.into_iter().zip(&mut g) {
        let mixed = left + theta * *right;
        *right += u * mixed + nu * previous;
        previous = mixed;
    }
    g.push(nu * previous);
    g
}

/// Keep one pending left polynomial per level while consuming the leaf words.
fn reduce_polynomials(words: impl Iterator<Item = Vec<E>>, levels: &[[E; 3]]) -> Vec<E> {
    let mut pending: [Option<Vec<E>>; INITIAL_LEVELS + 1] = core::array::from_fn(|_| None);
    let mut count = 0;
    for mut word in words {
        count += 1;
        for level in 0..=levels.len() {
            match pending[level].take() {
                Some(left) => word = combine_polynomials(left, word, levels[level]),
                None => {
                    pending[level] = Some(word);
                    break;
                }
            }
        }
    }
    debug_assert_eq!(count, 1 << levels.len());
    pending[levels.len()].take().unwrap()
}

fn divided_difference(poly: &PolynomialCoeffs<F>, z: E, opening: E) -> Vec<E> {
    let mut quotient = vec![E::ZERO; poly.len()];
    let mut carry = E::ZERO;
    for j in (1..poly.len()).rev() {
        carry = E::from(poly.coeffs[j]) + z * carry;
        quotient[j - 1] = carry;
    }
    debug_assert_eq!(E::from(poly.coeffs[0]) + z * carry, opening);
    quotient
}

pub(super) fn batch_polynomial(
    raw: &[&PolynomialCoeffs<F>],
    mask: &[PolynomialCoeffs<F>],
    openings: &[E],
    zeta: E,
    g_zeta: E,
    accumulator_start: usize,
    levels: &[[E; 3]],
    [u, nu]: [E; 2],
) -> PolynomialCoeffs<E> {
    debug_assert_eq!(mask.len(), 2);
    debug_assert_eq!(mask[0].len(), mask[1].len());
    debug_assert_eq!(levels.len(), INITIAL_LEVELS);
    debug_assert_eq!(openings.len(), raw.len() + 2);
    debug_assert!(raw.len() + openings.len() <= INITIAL_WORDS);
    let words = raw
        .iter()
        .map(|poly| poly.coeffs.iter().copied().map(E::from).collect())
        .chain(openings.iter().enumerate().map(|(i, &opening)| {
            if i < raw.len() {
                divided_difference(raw[i], zeta, opening)
            } else {
                divided_difference(raw[accumulator_start + i - raw.len()], g_zeta, opening)
            }
        }))
        .chain((raw.len() + openings.len()..INITIAL_WORDS).map(|_| Vec::new()));
    let combined = reduce_polynomials(words, levels);
    let mut coefficients: Vec<_> = mask[0]
        .coeffs
        .iter()
        .zip(&mask[1].coeffs)
        .map(|(&low, &high)| QuadraticExtension([low, high]))
        .collect();
    debug_assert!(combined.len() < coefficients.len());
    for (adjacent, p) in coefficients.iter_mut().zip(&combined) {
        *adjacent += u * *p;
    }
    for (adjacent, p) in coefficients[1..].iter_mut().zip(&combined) {
        *adjacent += nu * *p;
    }
    PolynomialCoeffs::new(coefficients)
}

pub(super) fn batch_value(
    raw: &[F],
    mask: E,
    openings: &[E],
    zeta: E,
    g_zeta: E,
    accumulator_start: usize,
    x: F,
    levels: &[[E; 3]],
    [u, nu]: [E; 2],
) -> E {
    debug_assert_eq!(levels.len(), INITIAL_LEVELS);
    debug_assert_eq!(openings.len(), raw.len() + 2);
    debug_assert!(raw.len() + openings.len() <= INITIAL_WORDS);
    let x = E::from(x);
    let mut words = [E::ZERO; INITIAL_WORDS];
    for (dst, &word) in words[..raw.len()].iter_mut().zip(raw) {
        *dst = E::from(word);
    }
    let inv_zeta = (x - zeta).inverse();
    let differences = &mut words[raw.len()..raw.len() + openings.len()];
    for ((dst, &value), &opening) in differences.iter_mut().zip(raw).zip(openings) {
        *dst = (E::from(value) - opening) * inv_zeta;
    }
    let inv_shifted = (x - g_zeta).inverse();
    for i in 0..2 {
        differences[raw.len() + i] =
            (E::from(raw[accumulator_start + i]) - openings[raw.len() + i]) * inv_shifted;
    }
    mask + (u + nu * x) * reduce_values(&mut words, x, levels)
}

pub(super) fn fold_polynomial(
    parent: PolynomialCoeffs<E>,
    levels: &[[E; 3]],
) -> PolynomialCoeffs<E> {
    let arity = 1 << levels.len();
    debug_assert_eq!(parent.len() % arity, 0);
    let words = (0..arity).map(|offset| {
        parent.coeffs[offset..]
            .iter()
            .step_by(arity)
            .copied()
            .collect()
    });
    let folded = reduce_polynomials(words, levels);
    debug_assert_eq!(folded.len(), parent.len() / arity + levels.len());
    PolynomialCoeffs::new(folded)
}

pub(super) fn fold_value(x: F, within: usize, evals: &[E], levels: &[[E; 3]]) -> E {
    let bits = levels.len();
    let arity = 1 << bits;
    debug_assert_eq!(evals.len(), arity);
    debug_assert!(within < arity);
    let generator = F::primitive_root_of_unity(bits);
    let start = x * generator.exp_u64((arity - reverse_bits(within, bits)) as u64);
    let natural_order = (0..arity).map(|i| evals[reverse_bits(i, bits)]).collect();
    let mut coefficients = PolynomialValues::new(natural_order)
        .coset_ifft(E::from(start))
        .coeffs;
    let child = E::from(x.exp_power_of_2(bits));
    reduce_values(&mut coefficients, child, levels)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn extension(i: usize) -> E {
        QuadraticExtension([F::from_canonical_usize(i), F::from_canonical_usize(i + 2)])
    }

    fn challenges(count: usize) -> Vec<[E; 3]> {
        (0..count)
            .map(|i| core::array::from_fn(|j| extension(i * 3 + j + 1)))
            .collect()
    }

    #[test]
    fn affine_schedule_has_minimal_initial_slack() {
        let n = 4096;
        assert_eq!(degree_schedule(n, &[3, 3]).unwrap(), [4136, 520, 68]);
        for folds in [&[3, 3][..], &[4, 3], &[6], &[4, 2, 3]] {
            let schedule = degree_schedule(n, folds).unwrap();
            let valid = |mut degree: usize| {
                for &bits in folds {
                    if degree % (1 << bits) != 0 {
                        return false;
                    }
                    degree = (degree >> bits) + bits;
                }
                true
            };
            assert!(valid(schedule[0]));
            assert!((n + 10..schedule[0]).all(|degree| !valid(degree)));
        }
    }

    #[test]
    fn affine_batch_matches_pointwise_combination() {
        let n = 64;
        let d0 = degree_schedule(n, &[3, 3]).unwrap()[0];
        let raw: Vec<_> = (0..206)
            .map(|j| {
                PolynomialCoeffs::new(
                    (0..n)
                        .map(|i| F::from_canonical_usize((i + 1) * (j + 2) + j))
                        .collect(),
                )
            })
            .collect();
        let raw_refs: Vec<_> = raw.iter().collect();
        let mask: Vec<_> = (0..2)
            .map(|j| {
                PolynomialCoeffs::new(
                    (0..d0)
                        .map(|i| F::from_canonical_usize(i * (j + 7) + j))
                        .collect(),
                )
            })
            .collect();
        let zeta = extension(51);
        let g_zeta = zeta * E::from(F::primitive_root_of_unity(6));
        let accumulator_start = 178;
        let mut openings: Vec<_> = raw
            .iter()
            .map(|poly| poly.to_extension::<2>().eval(zeta))
            .collect();
        openings.extend(
            raw[accumulator_start..accumulator_start + 2]
                .iter()
                .map(|poly| poly.to_extension::<2>().eval(g_zeta)),
        );
        let levels = challenges(INITIAL_LEVELS);
        let last = [extension(30), extension(41)];
        let aggregate = batch_polynomial(
            &raw_refs,
            &mask,
            &openings,
            zeta,
            g_zeta,
            accumulator_start,
            &levels,
            last,
        );
        assert_eq!(aggregate.len(), d0);
        for x in [17, 101].map(F::from_canonical_usize) {
            let raw_values: Vec<_> = raw.iter().map(|poly| poly.eval(x)).collect();
            let mask_value = QuadraticExtension([mask[0].eval(x), mask[1].eval(x)]);
            let value = batch_value(
                &raw_values,
                mask_value,
                &openings,
                zeta,
                g_zeta,
                accumulator_start,
                x,
                &levels,
                last,
            );
            assert_eq!(value, aggregate.eval(E::from(x)));
        }
    }

    #[test]
    fn affine_folds_match_all_slots_on_registered_domains() {
        for folds in [&[1][..], &[2], &[3], &[4], &[5], &[6], &[3, 3], &[4, 3]] {
            let degrees = degree_schedule(128, folds).unwrap();
            let mut parent = PolynomialCoeffs::new((0..degrees[0]).map(extension).collect());
            let mut domain = 1usize << 11;
            let mut shift = F::coset_shift();
            for (round, &bits) in folds.iter().enumerate() {
                let levels = challenges(bits);
                let arity = 1 << bits;
                let log_size = domain.trailing_zeros() as usize;
                let generator = F::primitive_root_of_unity(log_size);
                let mut padded = parent.clone();
                padded.coeffs.resize(domain, E::ZERO);
                let values = padded.coset_fft(E::from(shift));
                let child = fold_polynomial(parent, &levels);
                assert_eq!(child.len(), degrees[round + 1]);
                for block in 0..domain / arity {
                    let evals: Vec<_> = (0..arity)
                        .map(|within| values.values[reverse_bits(block * arity + within, log_size)])
                        .collect();
                    for within in 0..arity {
                        let exponent = reverse_bits(block * arity + within, log_size);
                        let x = shift * generator.exp_u64(exponent as u64);
                        let expected = child.eval(E::from(x.exp_power_of_2(bits)));
                        assert_eq!(fold_value(x, within, &evals, &levels), expected);
                    }
                }
                parent = child;
                domain /= arity;
                shift = shift.exp_power_of_2(bits);
            }
        }
    }
}
