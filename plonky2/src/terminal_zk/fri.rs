use super::*;
use crate::fri::verifier::compute_evaluation;

pub(super) fn commit(
    verifier: &Verifier,
    nonce: [u8; 32],
    polynomial: PolynomialCoeffs<E>,
    transcript: &mut Transcript,
) -> Result<(Vec<MerkleTree>, Vec<E>)> {
    let params = &verifier.parameters;
    let mut coefficients = polynomial;
    let schedule = params.degree_schedule(verifier.common.degree())?;
    let mut domain = verifier.common.degree() << params.rate_bits;
    let mut shift = F::MULTIPLICATIVE_GROUP_GENERATOR;
    let mut trees = Vec::with_capacity(params.folds.len());
    for (round, &bits) in params.folds.iter().enumerate() {
        let arity = 1 << bits;
        ensure!(
            coefficients.len() == schedule[round],
            "FRI coefficient degree schedule"
        );
        let values = evaluate_on_domain(&coefficients, domain, E::from(shift));
        let log_size = log2_strict(values.len());
        let mut flat = vec![F::ZERO; 2 * values.len()];
        flat.par_chunks_mut(2).enumerate().for_each(|(index, dst)| {
            dst.copy_from_slice(&values.values[reverse_bits(index, log_size)].0);
        });
        let tree = MerkleTree::new(
            verifier.tree_context(nonce, 4 + round as u32),
            2 * arity,
            flat,
            false,
        );
        transcript.append(ROLE_FRI_ROOT, &tree.root());
        let challenge = fold_challenges(transcript, &params.batching, round, bits)?;
        coefficients = match challenge {
            FoldChallenges::Affine(levels) => affine::fold_polynomial(coefficients, &levels),
            FoldChallenges::Powers(beta) => PolynomialCoeffs::new(
                coefficients
                    .coeffs
                    .par_chunks_exact(arity)
                    .map(|chunk| {
                        chunk
                            .iter()
                            .rev()
                            .fold(E::ZERO, |value, &coefficient| value * beta + coefficient)
                    })
                    .collect(),
            ),
        };
        ensure!(
            coefficients.len() == schedule[round + 1],
            "FRI folded degree schedule"
        );
        domain >>= bits;
        shift = shift.exp_u64(arity as u64);
        trees.push(tree);
    }
    append_extensions(transcript, ROLE_FINAL, &coefficients.coeffs);
    Ok((trees, coefficients.coeffs))
}

pub(super) fn verify_queries(verifier: &Verifier, proof: &Proof, ch: &Challenges) -> Result<()> {
    let common = &verifier.common;
    let params = &verifier.parameters;
    let log_size = common.degree_bits() + params.rate_bits;
    let widths = verifier.widths();
    let roots = [
        verifier.constants_root,
        proof.roots[0],
        proof.roots[1],
        proof.roots[2],
    ];
    let generator = F::primitive_root_of_unity(log_size);
    for (query, &index) in proof.queries.iter().zip(&ch.indices) {
        ensure!(query.folds.len() == params.folds.len(), "fold query count");
        for tree in 0..4 {
            ensure!(
                query.initial.values[tree].len() == widths[tree],
                "initial query width"
            );
            if tree == 0 && verifier.derives_fixed() {
                // The only callers validate these values against the immutable
                // key or obtain them directly from the private decoder path.
                ensure!(query.initial.paths[tree].is_empty(), "derived fixed path");
                continue;
            }
            ensure!(
                hash::verify(
                    verifier.tree_context(proof.nonce, tree as u32),
                    roots[tree],
                    index,
                    &query.initial.values[tree],
                    &query.initial.paths[tree],
                    log_size
                ),
                "initial authentication"
            );
        }
        let mut x = F::MULTIPLICATIVE_GROUP_GENERATOR
            * generator.exp_u64(reverse_bits(index, log_size) as u64);
        let mut previous = batch_value(verifier, proof, ch, &query.initial, x);
        let mut position = index;
        let mut height = log_size;
        for (round, (&bits, step)) in params.folds.iter().zip(&query.folds).enumerate() {
            let arity = 1 << bits;
            ensure!(step.values.len() == arity, "fold query width");
            let within = position & (arity - 1);
            ensure!(
                step.values[within] == previous,
                "FRI batch/fold consistency"
            );
            let flat: Vec<F> = step.values.iter().flat_map(|value| value.0).collect();
            position >>= bits;
            height -= bits;
            ensure!(
                hash::verify(
                    verifier.tree_context(proof.nonce, 4 + round as u32),
                    proof.fri_roots[round],
                    position,
                    &flat,
                    &step.path,
                    height
                ),
                "fold authentication"
            );
            previous = fold_evaluation(x, within, bits, &step.values, &ch.folds[round]);
            x = x.exp_u64(arity as u64);
        }
        let final_value = proof
            .final_coefficients
            .iter()
            .rev()
            .fold(E::ZERO, |value, &coefficient| {
                value * E::from(x) + coefficient
            });
        ensure!(final_value == previous, "FRI final evaluation");
    }
    Ok(())
}

pub(super) fn fold_evaluation(
    x: F,
    within: usize,
    bits: usize,
    values: &[E],
    challenge: &FoldChallenges,
) -> E {
    match challenge {
        FoldChallenges::Powers(beta) => compute_evaluation::<F, 2>(x, within, bits, values, *beta),
        FoldChallenges::Affine(levels) => affine::fold_value(x, within, values, levels),
    }
}
