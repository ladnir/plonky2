use anyhow::{ensure, Result};
use plonky2_maybe_rayon::*;

use crate::field::extension::quadratic::QuadraticExtension;
use crate::field::extension::Extendable;
use crate::field::fft::fft_root_table;
use crate::field::goldilocks_field::GoldilocksField;
use crate::field::polynomial::{PolynomialCoeffs, PolynomialValues};
use crate::field::types::{Field, Sample};
use crate::field::zero_poly_coset::ZeroPolyOnCoset;
use crate::hash::hash_types::HashOut;
use crate::plonk::circuit_data::CommonCircuitData;
use crate::plonk::plonk_common::eval_l_0;
use crate::plonk::vanishing_poly::{
    evaluate_gate_constraints, evaluate_gate_constraints_base_batch,
};
use crate::plonk::vars::{EvaluationVars, EvaluationVarsBaseBatch};

type F = GoldilocksField;
type E = QuadraticExtension<F>;

const ROUTED_WIRES: usize = 37;
const WIRES: usize = 135;
const ACCUMULATOR_COLUMNS: usize = 10;
const QUOTIENT_BITS: usize = 3;
const QUOTIENT_FACTOR: usize = 1 << QUOTIENT_BITS;
const CHUNKS: usize = 9;
const OVERLAP: usize = 9;
const BATCH_SIZE: usize = 32;

pub(super) fn validate_common(common: &CommonCircuitData<F, 2>) -> Result<()> {
    let config = &common.config;
    ensure!(
        !config.zero_knowledge
            && config.num_wires == WIRES
            && config.num_routed_wires == ROUTED_WIRES
            && config.num_challenges == 2
            && config.max_quotient_degree_factor == QUOTIENT_FACTOR
            && common.quotient_degree_factor == QUOTIENT_FACTOR
            && common.num_lookup_polys == 0
            && common.num_lookup_selectors == 0
            && common.luts.is_empty()
            && common.k_is.len() == ROUTED_WIRES
            && common.degree() >= 8 * OVERLAP,
        "unsupported terminal ZK circuit configuration"
    );

    let selectors = &common.selectors_info;
    ensure!(
        selectors.selector_indices.len() == common.gates.len(),
        "invalid terminal ZK gate selectors"
    );
    for (index, gate) in common.gates.iter().enumerate() {
        let group = selectors.groups.get(selectors.selector_indices[index]);
        ensure!(
            group.is_some_and(|group| group.contains(&index)
                && gate.0.degree() + group.len() - usize::from(selectors.groups.len() == 1)
                    <= QUOTIENT_FACTOR + 1),
            "terminal ZK gate constraint exceeds the quotient degree bound"
        );
    }
    Ok(())
}

// When G=E, these are coefficients in E of 1 and theta in E tensor_F E.
// In particular theta^2 is the quadratic nonresidue, even at extension points.
type Coordinates<G> = [G; 2];

#[inline(always)]
fn mul<G: Field + From<F>>(a: Coordinates<G>, b: Coordinates<G>) -> Coordinates<G> {
    let low = a[0] * b[0];
    let high = a[1] * b[1];
    [
        low + high * G::from(<F as Extendable<2>>::W),
        (a[0] + a[1]) * (b[0] + b[1]) - low - high,
    ]
}

struct Permutation<G> {
    beta: Coordinates<G>,
    gamma: Coordinates<G>,
    identity_betas: [Coordinates<G>; ROUTED_WIRES],
}

impl<G: Field + From<F>> Permutation<G> {
    fn new(k_is: &[F], beta: E, gamma: E) -> Self {
        let beta = beta.0.map(G::from);
        let gamma = gamma.0.map(G::from);
        let identity_betas = core::array::from_fn(|j| beta.map(|b| b * G::from(k_is[j])));
        Self {
            beta,
            gamma,
            identity_betas,
        }
    }

    #[inline(always)]
    fn product_chunk<const START: usize, const COUNT: usize>(
        &self,
        x: G,
        wires: &[G],
        sigmas: &[G],
    ) -> (Coordinates<G>, Coordinates<G>) {
        let mut numerator = [G::ONE, G::ZERO];
        let mut denominator = [G::ONE, G::ZERO];
        for j in START..START + COUNT {
            let w = wires[j] + self.gamma[0];
            let [id_beta_0, id_beta_1] = self.identity_betas[j];
            numerator = mul(
                numerator,
                [w + id_beta_0 * x, self.gamma[1] + id_beta_1 * x],
            );
            denominator = mul(
                denominator,
                [
                    w + self.beta[0] * sigmas[j],
                    self.gamma[1] + self.beta[1] * sigmas[j],
                ],
            );
        }
        (numerator, denominator)
    }

    #[inline(always)]
    fn products(&self, x: G, wires: &[G], sigmas: &[G]) -> [(Coordinates<G>, Coordinates<G>); 5] {
        [
            self.product_chunk::<0, 8>(x, wires, sigmas),
            self.product_chunk::<8, 8>(x, wires, sigmas),
            self.product_chunk::<16, 7>(x, wires, sigmas),
            self.product_chunk::<23, 7>(x, wires, sigmas),
            self.product_chunk::<30, 7>(x, wires, sigmas),
        ]
    }

    #[inline(always)]
    fn constraints(
        &self,
        x: G,
        wires: &[G],
        sigmas: &[G],
        accumulators: &[G],
        next_z: [G; 2],
        l_0: G,
    ) -> [[G; 2]; 6] {
        let products = self.products(x, wires, sigmas);
        let mut constraints = [[G::ZERO; 2]; 6];
        constraints[0] = [l_0 * (accumulators[0] - G::ONE), l_0 * accumulators[1]];
        let mut right = [accumulators[0], accumulators[1]];
        for (j, (numerator, denominator)) in products.into_iter().enumerate() {
            let left = right;
            right = if j == 4 {
                next_z
            } else {
                [accumulators[2 * j + 2], accumulators[2 * j + 3]]
            };
            let lhs = mul(left, numerator);
            let rhs = mul(right, denominator);
            constraints[j + 1] = [lhs[0] - rhs[0], lhs[1] - rhs[1]];
        }
        constraints
    }
}

/// Columns are Z0, Z1, P1_0, P1_1, ..., P4_0, P4_1.
pub(super) fn accumulators(
    common: &CommonCircuitData<F, 2>,
    wires: &[PolynomialValues<F>],
    sigma_rows: &[Vec<F>],
    subgroup: &[F],
    beta: E,
    gamma: E,
) -> Result<Vec<PolynomialValues<F>>> {
    validate_common(common)?;
    let n = common.degree();
    ensure!(
        wires.len() == WIRES
            && wires.iter().all(|wire| wire.len() == n)
            && sigma_rows.len() == n
            && sigma_rows.iter().all(|row| row.len() == ROUTED_WIRES)
            && subgroup.len() == n,
        "invalid terminal permutation trace dimensions"
    );

    let permutation = Permutation::<F>::new(&common.k_is, beta, gamma);
    let mut numerators = Vec::with_capacity(5 * n);
    let mut denominators = Vec::with_capacity(5 * n);
    for (row, (&x, sigma_row)) in subgroup.iter().zip(sigma_rows).enumerate() {
        let routed: [F; ROUTED_WIRES] = core::array::from_fn(|j| wires[j].values[row]);
        for (numerator, denominator) in permutation.products(x, &routed, sigma_row) {
            numerators.push(QuadraticExtension(numerator));
            denominators.push(QuadraticExtension(denominator));
        }
    }
    // A product is zero in E exactly when one of its factors is zero.
    ensure!(
        denominators.iter().all(|value| !value.is_zero()),
        "zero terminal permutation denominator"
    );
    let inverses = E::batch_multiplicative_inverse(&denominators);
    let mut columns = vec![PolynomialValues::zero(n); ACCUMULATOR_COLUMNS];
    let mut z = E::ONE;
    for (index, (numerator, inverse)) in numerators.into_iter().zip(inverses).enumerate() {
        let column = 2 * (index % 5);
        let row = index / 5;
        columns[column].values[row] = z.0[0];
        columns[column + 1].values[row] = z.0[1];
        z *= numerator * inverse;
    }
    ensure!(z == E::ONE, "terminal permutation product does not close");
    Ok(columns)
}

#[inline(always)]
fn combine<G: Field>(
    permutation: [[G; 2]; 6],
    gates: impl Iterator<Item = G>,
    alphas: [G; 2],
) -> [G; 2] {
    let mut sums = [G::ZERO; 2];
    for constraint in permutation.into_iter().flatten().chain(gates) {
        sums[0] = sums[0] * alphas[0] + constraint;
        sums[1] = sums[1] * alphas[1] + constraint;
    }
    sums
}

pub(super) fn eval_constraints(
    common: &CommonCircuitData<F, 2>,
    x: E,
    vars: EvaluationVars<F, 2>,
    sigmas: &[E],
    accumulators: &[E],
    next_z: [E; 2],
    beta: E,
    gamma: E,
    alphas: [F; 2],
) -> [E; 2] {
    let permutation = Permutation::<E>::new(&common.k_is, beta, gamma).constraints(
        x,
        vars.local_wires,
        sigmas,
        accumulators,
        next_z,
        eval_l_0(common.degree(), x),
    );
    combine(
        permutation,
        evaluate_gate_constraints(common, vars).into_iter(),
        alphas.map(E::from),
    )
}

fn eval_coset_batch(polys: &[PolynomialValues<F>], start: usize, batch: &mut [F]) {
    for (poly, out) in polys.iter().zip(batch.chunks_exact_mut(BATCH_SIZE)) {
        out.copy_from_slice(&poly.values[start..start + BATCH_SIZE]);
    }
}

pub(super) fn quotient_polynomials(
    common: &CommonCircuitData<F, 2>,
    constants_sigmas: &[PolynomialCoeffs<F>],
    wires: &[PolynomialCoeffs<F>],
    accumulators: &[PolynomialCoeffs<F>],
    public_inputs_hash: &HashOut<F>,
    beta: E,
    gamma: E,
    alphas: [F; 2],
) -> Result<[PolynomialCoeffs<F>; 2]> {
    validate_common(common)?;
    let n = common.degree();
    ensure!(
        constants_sigmas.len() == common.sigmas_range().end
            && wires.len() == WIRES
            && accumulators.len() == ACCUMULATOR_COLUMNS
            && constants_sigmas
                .iter()
                .chain(wires)
                .chain(accumulators)
                .all(|poly| poly.len() == n),
        "invalid terminal quotient polynomial dimensions"
    );

    let size = n * QUOTIENT_FACTOR;
    let shift = F::coset_shift();
    let fft_roots = fft_root_table(size);
    let evaluate = |poly: &PolynomialCoeffs<F>| {
        poly.lde(QUOTIENT_BITS)
            .coset_fft_with_options(shift, Some(QUOTIENT_BITS), Some(&fft_roots))
    };
    let constants_sigmas: Vec<_> = constants_sigmas.par_iter().map(evaluate).collect();
    let wires: Vec<_> = wires.par_iter().map(evaluate).collect();
    let accumulators: Vec<_> = accumulators.par_iter().map(evaluate).collect();
    let constants = &constants_sigmas[common.constants_range()];
    let sigmas = &constants_sigmas[common.sigmas_range()];
    let points: Vec<F> = F::two_adic_subgroup(common.degree_bits() + QUOTIENT_BITS)
        .into_iter()
        .map(|point| shift * point)
        .collect();
    let n_field = F::from_canonical_usize(n);
    let l_0_denominators: Vec<_> = points.iter().map(|&x| n_field * (x - F::ONE)).collect();
    let l_0_inverses = F::batch_multiplicative_inverse(&l_0_denominators);
    let zero_poly = ZeroPolyOnCoset::<F>::new(common.degree_bits(), QUOTIENT_BITS);
    let permutation = Permutation::<F>::new(&common.k_is, beta, gamma);

    let batches: Vec<_> = points
        .par_chunks(BATCH_SIZE)
        .enumerate()
        .map(|(batch_index, points)| {
            let start = batch_index * BATCH_SIZE;
            let mut batch_constants = vec![F::ZERO; constants.len() * BATCH_SIZE];
            let mut batch_wires = [F::ZERO; WIRES * BATCH_SIZE];
            eval_coset_batch(constants, start, &mut batch_constants);
            eval_coset_batch(&wires, start, &mut batch_wires);
            let vars = EvaluationVarsBaseBatch::new(
                BATCH_SIZE,
                &batch_constants,
                &batch_wires,
                public_inputs_hash,
            );
            let gates = evaluate_gate_constraints_base_batch(common, vars);
            core::array::from_fn::<_, BATCH_SIZE, _>(|offset| {
                let i = start + offset;
                let next = (i + QUOTIENT_FACTOR) % size;
                let local_wires: [F; ROUTED_WIRES] =
                    core::array::from_fn(|j| batch_wires[j * BATCH_SIZE + offset]);
                let local_sigmas: [F; ROUTED_WIRES] = core::array::from_fn(|j| sigmas[j].values[i]);
                let local_accumulators: [F; ACCUMULATOR_COLUMNS] =
                    core::array::from_fn(|j| accumulators[j].values[i]);
                let next_z = [accumulators[0].values[next], accumulators[1].values[next]];
                let l_0 = zero_poly.eval(i) * l_0_inverses[i];
                let constraints = permutation.constraints(
                    points[offset],
                    &local_wires,
                    &local_sigmas,
                    &local_accumulators,
                    next_z,
                    l_0,
                );
                combine(
                    constraints,
                    gates[offset..].iter().step_by(BATCH_SIZE).copied(),
                    alphas,
                )
                .map(|value| value * zero_poly.eval_inverse(i))
            })
        })
        .collect();

    // Constraint degree <= 9(n - 1). A valid quotient has degree <= 8n - 9.
    let quotients = core::array::from_fn(|j| {
        let values = batches.iter().flatten().map(|value| value[j]).collect();
        PolynomialValues::new(values).coset_ifft(shift)
    });
    ensure!(
        quotients
            .iter()
            .all(|quotient| quotient.degree_plus_one() <= size - 8),
        "terminal quotient exceeds its degree bound"
    );
    Ok(quotients)
}

fn offsets(n: usize, h: usize) -> [usize; CHUNKS] {
    core::array::from_fn(|i| if i == CHUNKS - 1 { 7 * n } else { i * (n - h) })
}

pub(super) fn reconstruct_quotient(chunks: &[E], n: usize, x: E) -> E {
    reconstruct_quotient_with_overlap(chunks, n, x, OVERLAP)
}

pub(super) fn reconstruct_quotient_with_overlap(chunks: &[E], n: usize, x: E, h: usize) -> E {
    debug_assert_eq!(chunks.len(), CHUNKS);
    debug_assert!(h > 0 && h <= n / 8);
    let early_step = x.exp_u64((n - h) as u64);
    let late_step = x.exp_u64((7 * h) as u64);
    let mut value = chunks[7] + late_step * chunks[8];
    for &chunk in chunks[..7].iter().rev() {
        value = chunk + early_step * value;
    }
    value
}

fn validate_overlap(n: usize, h: usize) -> Result<usize> {
    ensure!(h > 0 && h <= n / 8, "invalid quotient overlap");
    n.checked_mul(QUOTIENT_FACTOR)
        .ok_or_else(|| anyhow::anyhow!("terminal quotient dimension overflow"))
}

fn quotient_chunks_with_masks(
    quotient: &PolynomialCoeffs<F>,
    n: usize,
    masks: &[Vec<F>; CHUNKS - 1],
) -> Result<Vec<PolynomialCoeffs<F>>> {
    let h = masks[0].len();
    let size = validate_overlap(n, h)?;
    ensure!(
        masks.iter().all(|mask| mask.len() == h) && quotient.degree_plus_one() <= size,
        "invalid quotient chunk dimensions"
    );
    let offsets = offsets(n, h);
    let mut chunks = vec![PolynomialCoeffs::zero(n); CHUNKS];
    for (i, (chunk, &offset)) in chunks.iter_mut().zip(&offsets).enumerate() {
        let end = offsets.get(i + 1).copied().unwrap_or(size);
        let source_end = end.min(quotient.len());
        if source_end > offset {
            chunk.coeffs[..source_end - offset]
                .copy_from_slice(&quotient.coeffs[offset..source_end]);
        }
    }
    for (i, mask) in masks.iter().enumerate() {
        let gap = offsets[i + 1] - offsets[i];
        for (j, &coefficient) in mask.iter().enumerate() {
            chunks[i].coeffs[gap + j] += coefficient;
            chunks[i + 1].coeffs[j] -= coefficient;
        }
    }
    Ok(chunks)
}

/// Quotient-major order, with nine chunks per quotient.
pub(super) fn masked_quotient_chunks(
    quotients: &[PolynomialCoeffs<F>; 2],
    n: usize,
) -> Result<Vec<PolynomialCoeffs<F>>> {
    masked_quotient_chunks_with_overlap(quotients, n, OVERLAP)
}

pub(super) fn masked_quotient_chunks_with_overlap(
    quotients: &[PolynomialCoeffs<F>; 2],
    n: usize,
    h: usize,
) -> Result<Vec<PolynomialCoeffs<F>>> {
    validate_overlap(n, h)?;
    let mut chunks = Vec::with_capacity(2 * CHUNKS);
    for quotient in quotients {
        let masks = core::array::from_fn(|_| F::rand_vec(h));
        chunks.extend(quotient_chunks_with_masks(quotient, n, &masks)?);
    }
    Ok(chunks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hash::poseidon::PoseidonHash;
    use crate::iop::generator::generate_partial_witness;
    use crate::iop::witness::PartialWitness;
    use crate::plonk::circuit_builder::CircuitBuilder;
    use crate::plonk::circuit_data::CircuitConfig;
    use crate::plonk::config::{Hasher, PoseidonGoldilocksConfig};

    #[test]
    fn terminal_pairs_swap_actual_sigma_labels_and_satisfy_quotient() {
        let mut config = CircuitConfig::standard_recursion_config();
        config.num_routed_wires = ROUTED_WIRES;
        let mut builder = CircuitBuilder::new(config);
        let public = F::from_canonical_u64(23);
        let target = builder.constant(public);
        builder.register_public_input(target);
        builder.enable_terminal_zk_mask_rows();
        let circuit = builder.build::<PoseidonGoldilocksConfig>();
        let prover = &circuit.prover_only;
        let common = &circuit.common;
        let n = common.degree();
        let subgroup = &prover.subgroup;
        let sigmas = &prover.sigmas;
        let k_is = &common.k_is;
        let is_pair = |first: usize| {
            (0..ROUTED_WIRES).all(|column| {
                sigmas[first][column] == k_is[column] * subgroup[first + 1]
                    && sigmas[first + 1][column] == k_is[column] * subgroup[first]
            })
        };
        let pairs: Vec<_> = (0..n - 1).filter(|&row| is_pair(row)).collect();
        assert_eq!(pairs.len(), 240);
        let first = pairs[0];
        assert!(first >= 32);
        let partition = generate_partial_witness(PartialWitness::new(), prover, common).unwrap();
        for row in first - 32..first {
            for column in 0..WIRES {
                use crate::iop::target::Target;
                use crate::iop::witness::Witness;
                assert!(partition
                    .try_get_target(Target::wire(row, column))
                    .is_some());
            }
            for column in 0..ROUTED_WIRES {
                assert_eq!(sigmas[row][column], k_is[column] * subgroup[row]);
            }
        }
        let witness = partition.full_witness();
        for (i, row) in pairs.into_iter().enumerate() {
            assert_eq!(row, first + 2 * i);
            for column in 0..ROUTED_WIRES {
                assert_eq!(
                    witness.get_wire(row, column),
                    witness.get_wire(row + 1, column)
                );
            }
        }

        let wires: Vec<_> = witness
            .wire_values
            .into_iter()
            .map(PolynomialValues::new)
            .collect();
        let beta = QuadraticExtension([F::ZERO, F::ONE]);
        let gamma = E::from(F::from_canonical_u64(17));
        let accum = accumulators(common, &wires, sigmas, subgroup, beta, gamma).unwrap();
        assert!(accumulators(common, &wires, sigmas, subgroup, E::ZERO, E::ZERO).is_err());

        let public_hash = PoseidonHash::hash_no_pad(&[public]);
        let fixed = &prover.constants_sigmas_commitment.polynomials;
        let wires: Vec<_> = wires.into_iter().map(PolynomialValues::ifft).collect();
        let accum: Vec<_> = accum.into_iter().map(PolynomialValues::ifft).collect();
        let alphas = [F::from_canonical_u64(13), F::from_canonical_u64(19)];
        let quotients = quotient_polynomials(
            common,
            fixed,
            &wires,
            &accum,
            &public_hash,
            beta,
            gamma,
            alphas,
        )
        .unwrap();
        let chunks = masked_quotient_chunks(&quotients, n).unwrap();

        let x = QuadraticExtension([F::from_canonical_u64(3), F::ONE]);
        let shifted_x = x * E::from(subgroup[1]);
        let evaluate = |polys: &[PolynomialCoeffs<F>]| -> Vec<E> {
            polys
                .iter()
                .map(|poly| poly.to_extension::<2>().eval(x))
                .collect()
        };
        let fixed = evaluate(fixed);
        let wires = evaluate(&wires);
        let next_z = core::array::from_fn(|j| accum[j].to_extension::<2>().eval(shifted_x));
        let accum = evaluate(&accum);
        let vars = EvaluationVars {
            local_constants: &fixed[common.constants_range()],
            local_wires: &wires,
            public_inputs_hash: &public_hash,
        };
        let constraints = eval_constraints(
            common,
            x,
            vars,
            &fixed[common.sigmas_range()],
            &accum,
            next_z,
            beta,
            gamma,
            alphas,
        );
        for (j, chunk_values) in evaluate(&chunks).chunks_exact(CHUNKS).enumerate() {
            let reconstructed = reconstruct_quotient(chunk_values, n, x);
            assert_eq!(reconstructed, quotients[j].to_extension::<2>().eval(x));
            assert_eq!(
                constraints[j],
                (x.exp_u64(n as u64) - E::ONE) * reconstructed
            );
        }
    }

    #[test]
    fn overlap_masks_cancel_as_polynomials_at_minimum_size() {
        let n = 8 * OVERLAP;
        let quotient = PolynomialCoeffs::new(
            (0..QUOTIENT_FACTOR * n)
                .map(|i| F::from_canonical_usize(i + 1))
                .collect(),
        );
        let masks = core::array::from_fn(|i| {
            (0..OVERLAP)
                .map(|j| F::from_canonical_usize(1 + i * OVERLAP + j))
                .collect()
        });
        let chunks = quotient_chunks_with_masks(&quotient, n, &masks).unwrap();
        assert!(chunks.iter().all(|chunk| chunk.len() == n));
        let mut reconstructed = vec![F::ZERO; QUOTIENT_FACTOR * n];
        for (chunk, offset) in chunks.iter().zip(offsets(n, OVERLAP)) {
            for (j, &coefficient) in chunk.coeffs.iter().enumerate() {
                reconstructed[offset + j] += coefficient;
            }
        }
        assert_eq!(reconstructed, quotient.coeffs);
    }

    #[test]
    fn larger_overlap_reconstructs_at_base_and_extension_points() {
        let h = 17;
        let n = 8 * h;
        let polys = [8 * n, 4 * n + 3].map(|len| {
            PolynomialCoeffs::new((0..len).map(|i| F::from_canonical_usize(i + 1)).collect())
        });
        let chunks = masked_quotient_chunks_with_overlap(&polys, n, h).unwrap();
        assert_eq!(chunks.len(), 2 * CHUNKS);
        assert!(chunks.iter().all(|chunk| chunk.len() == n));
        for (quotient, chunks) in polys.iter().zip(chunks.chunks_exact(CHUNKS)) {
            let quotient = quotient.to_extension::<2>();
            let chunks: Vec<_> = chunks
                .iter()
                .map(PolynomialCoeffs::to_extension::<2>)
                .collect();
            for x in [
                E::ZERO,
                E::from(F::from_canonical_usize(19)),
                QuadraticExtension([F::from_canonical_usize(23), F::ONE]),
            ] {
                let values: Vec<_> = chunks.iter().map(|chunk| chunk.eval(x)).collect();
                assert_eq!(
                    reconstruct_quotient_with_overlap(&values, n, x, h),
                    quotient.eval(x)
                );
            }
        }
        assert!(masked_quotient_chunks_with_overlap(&polys, n, 0).is_err());
        assert!(masked_quotient_chunks_with_overlap(&polys, n, h + 1).is_err());
    }
}
