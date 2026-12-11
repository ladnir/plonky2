//! Experimental native terminal proof with explicit polynomial masks.
//!
//! This is a separately registered protocol. Its parameters are not a certified
//! security level; see the wrapper's terminal ZK and soundness analyses.

mod affine;
mod algebra;
mod codec;
mod fri;
pub mod hash;

use std::sync::Arc;

use anyhow::{ensure, Result};
use hash::{Digest, MerkleTree, Transcript, TreeContext};
use plonky2_maybe_rayon::*;
use rand::rngs::OsRng;
use rand::RngCore;

use crate::field::extension::{Extendable, FieldExtension};
use crate::field::goldilocks_field::GoldilocksField;
use crate::field::polynomial::{PolynomialCoeffs, PolynomialValues};
use crate::field::types::{Field, PrimeField64, Sample};
use crate::iop::generator::generate_partial_witness;
use crate::iop::witness::{PartialWitness, Witness};
use crate::plonk::circuit_builder::CircuitBuilder;
use crate::plonk::circuit_data::{CircuitData, CommonCircuitData};
use crate::plonk::config::{GenericConfig, Hasher, KeccakGoldilocksConfig};
use crate::plonk::vars::EvaluationVars;
use crate::util::serialization::DefaultGateSerializer;
use crate::util::{log2_strict, reverse_bits};

pub type F = GoldilocksField;
pub type E = <F as Extendable<2>>::Extension;
type C = KeccakGoldilocksConfig;

const NONCE_ZERO: [u8; 32] = [0; 32];
const ROLE_WIRES: u32 = 1;
const ROLE_PERMUTATION: u32 = 2;
const ROLE_QUOTIENT: u32 = 3;
const ROLE_OPENINGS: u32 = 4;
const ROLE_FRI_ROOT: u32 = 5;
const ROLE_FINAL: u32 = 6;
const ROLE_WORK: u32 = 7;
const ROLE_PERM_CHALLENGE: u32 = 100;
const ROLE_QUOTIENT_CHALLENGE: u32 = 101;
const ROLE_DEEP: u32 = 102;
const ROLE_BATCH: u32 = 103;
const ROLE_FOLD: u32 = 104;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Batching {
    Powers,
    Affine,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum FixedColumns {
    Merkle,
    Derived,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Parameters {
    pub batching: Batching,
    pub fixed_columns: FixedColumns,
    pub rate_bits: usize,
    pub queries: usize,
    pub work_bits: u32,
    pub folds: Vec<usize>,
}

impl Parameters {
    /// Communication candidate, with unresolved concrete soundness accounting.
    pub fn size40(degree_bits: usize) -> Self {
        Self {
            batching: Batching::Powers,
            fixed_columns: FixedColumns::Merkle,
            rate_bits: 11,
            queries: 7,
            work_bits: 24,
            folds: if degree_bits <= 12 {
                vec![3, 3]
            } else {
                vec![4, 3]
            },
        }
    }

    fn validate(&self, degree_bits: usize) -> Result<()> {
        ensure!(
            (1..=if self.batching == Batching::Affine {
                15
            } else {
                7
            })
                .contains(&self.queries),
            "query count exceeds the proved mask budget"
        );
        ensure!(
            self.rate_bits > 0 && degree_bits + self.rate_bits <= 32,
            "invalid LDE domain"
        );
        ensure!(self.work_bits <= 48, "unsupported work bound");
        ensure!(
            !self.folds.is_empty() && self.folds.iter().all(|a| (1..=6).contains(a)),
            "invalid fold schedule"
        );
        ensure!(
            self.folds.iter().sum::<usize>() <= degree_bits,
            "fold schedule exceeds degree"
        );
        let n = 1usize << degree_bits;
        let mut domain = n << self.rate_bits;
        for (round, degree) in self.degree_schedule(n)?.into_iter().enumerate() {
            ensure!(degree < domain, "FRI degree bound reaches its domain size");
            if let Some(&bits) = self.folds.get(round) {
                domain >>= bits;
            }
        }
        Ok(())
    }

    /// Strict degree bounds. Domains remain n * 2^rate_bits, divided by each
    /// fold arity; expanded affine coefficient counts do not change domains.
    pub fn degree_schedule(&self, n: usize) -> Result<Vec<usize>> {
        ensure!(n.is_power_of_two(), "trace size must be a power of two");
        if self.batching == Batching::Affine {
            return affine::degree_schedule(n, &self.folds);
        }
        let mut out = vec![n];
        for &bits in &self.folds {
            out.push(out.last().copied().unwrap() >> bits);
        }
        Ok(out)
    }

    fn overlap(&self) -> usize {
        if self.batching == Batching::Affine {
            self.queries + 2
        } else {
            9
        }
    }

    fn encode(&self, out: &mut Vec<u8>) {
        if self.fixed_columns == FixedColumns::Derived {
            out.extend_from_slice(b"\xffDERIVED\x01");
        }
        // Preserve the registered powers protocol byte for byte. The affine
        // tag cannot be a valid powers rate (whose first word is at most 32).
        if self.batching == Batching::Affine {
            out.extend_from_slice(b"\xffAFFINE\x01");
        }
        out.extend_from_slice(&(self.rate_bits as u32).to_le_bytes());
        out.extend_from_slice(&(self.queries as u32).to_le_bytes());
        out.extend_from_slice(&self.work_bits.to_le_bytes());
        out.extend_from_slice(&(self.folds.len() as u32).to_le_bytes());
        for &fold in &self.folds {
            out.extend_from_slice(&(fold as u32).to_le_bytes());
        }
    }
}

#[derive(Clone, Debug)]
pub struct Verifier {
    common: CommonCircuitData<F, 2>,
    parameters: Parameters,
    constants_root: Digest,
    constants_namespace: [u8; 32],
    registration_digest: [u8; 32],
    fixed_coefficients: Option<Arc<[PolynomialCoeffs<F>]>>,
}

pub struct Prover {
    data: CircuitData<F, C, 2>,
    constants: Arc<[PolynomialCoeffs<F>]>,
    constants_tree: Option<MerkleTree>,
    verifier: Verifier,
}

impl core::fmt::Debug for Prover {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter
            .debug_struct("Prover")
            .field("verifier", &self.verifier)
            .finish_non_exhaustive()
    }
}

#[derive(Clone, Debug)]
pub struct InitialQuery {
    pub values: [Vec<F>; 4],
    pub paths: [Vec<Digest>; 4],
}

#[derive(Clone, Debug)]
pub struct FoldQuery {
    pub values: Vec<E>,
    pub path: Vec<Digest>,
}

#[derive(Clone, Debug)]
pub struct Query {
    pub initial: InitialQuery,
    pub folds: Vec<FoldQuery>,
}

#[derive(Clone, Debug)]
pub struct Proof {
    pub nonce: [u8; 32],
    pub public_inputs: Vec<F>,
    pub roots: [Digest; 3],
    /// At zeta: constants/sigmas, wires, ten accumulator coordinates, 18 chunks;
    /// then the two grand-product coordinates at g*zeta.
    pub openings: Vec<E>,
    pub fri_roots: Vec<Digest>,
    pub final_coefficients: Vec<E>,
    pub work: u64,
    pub queries: Vec<Query>,
}

#[derive(Debug)]
enum BatchChallenges {
    Powers(E),
    Affine { levels: [[E; 3]; 9], mask: [E; 2] },
}

#[derive(Debug)]
enum FoldChallenges {
    Powers(E),
    Affine(Vec<[E; 3]>),
}

#[derive(Debug)]
struct Challenges {
    beta: E,
    gamma: E,
    quotient: [F; 2],
    zeta: E,
    batch: BatchChallenges,
    folds: Vec<FoldChallenges>,
    indices: Vec<usize>,
}

struct PrefixChallenges {
    transcript: Transcript,
    beta: E,
    gamma: E,
    quotient: [F; 2],
    zeta: E,
}

impl Prover {
    /// Append the explicit masking rows, then build an ordinary circuit index.
    /// The returned prover uses only the new terminal protocol.
    pub fn build(mut builder: CircuitBuilder<F, 2>, parameters: Parameters) -> Result<Self> {
        ensure!(
            builder.config.fri_config.affine_batch_levels().is_none(),
            "terminal index configuration must use the powers profile"
        );
        ensure!(
            parameters.rate_bits >= 3,
            "terminal index FFT requires rate_bits >= 3"
        );
        builder.enable_terminal_zk_mask_rows();
        let data = builder.build::<C>();
        Self::from_masked_data(data, parameters)
    }

    fn from_masked_data(mut data: CircuitData<F, C, 2>, parameters: Parameters) -> Result<Self> {
        let common = &data.common;
        algebra::validate_common(common)?;
        parameters.validate(common.degree_bits())?;
        ensure!(
            common.config.num_wires == 135 && common.config.num_routed_wires == 37,
            "unsupported terminal widths"
        );
        ensure!(
            common.config.num_challenges == 2 && common.quotient_degree_factor == 8,
            "unsupported quotient parameters"
        );
        ensure!(
            common.num_lookup_polys == 0 && common.luts.is_empty(),
            "terminal lookups unsupported"
        );
        ensure!(
            common.num_constants <= 55,
            "too many columns for the fixed affine batch"
        );
        ensure!(
            parameters.rate_bits == common.config.fri_config.rate_bits,
            "index and terminal rate differ"
        );
        let constants: Arc<[PolynomialCoeffs<F>]> =
            core::mem::take(&mut data.prover_only.constants_sigmas_commitment.polynomials).into();
        ensure!(
            constants.len() == common.num_constants + 37,
            "missing constants/sigmas"
        );
        let common_bytes = common
            .to_bytes(&DefaultGateSerializer)
            .map_err(|e| anyhow::anyhow!("common data serialization: {e:?}"))?;
        let mut index_bytes = b"monad-terminal-zk-v1".to_vec();
        parameters.encode(&mut index_bytes);
        index_bytes.extend_from_slice(&common_bytes);
        let constants_namespace = hash::hash256(0x1000, &index_bytes);
        let old_tree =
            core::mem::take(&mut data.prover_only.constants_sigmas_commitment.merkle_tree);
        let (constants_tree, constants_root, fixed_coefficients) = if parameters.fixed_columns
            == FixedColumns::Derived
        {
            // The builder's index tree is not used by this registered format.
            drop(old_tree);
            index_bytes.extend_from_slice(&(constants.len() as u64).to_le_bytes());
            index_bytes.extend_from_slice(&(common.degree() as u64).to_le_bytes());
            for polynomial in constants.iter() {
                ensure!(
                    polynomial.len() == common.degree(),
                    "fixed coefficient count"
                );
                for &coefficient in &polynomial.coeffs {
                    index_bytes.extend_from_slice(&coefficient.to_canonical_u64().to_le_bytes());
                }
            }
            (None, [0; 25], Some(Arc::clone(&constants)))
        } else {
            let flat: Vec<F> = old_tree.leaves.into_iter().flatten().collect();
            let context = TreeContext {
                namespace: constants_namespace,
                nonce: NONCE_ZERO,
                tree_id: 0,
            };
            let tree = MerkleTree::new(context, constants.len(), flat, false);
            let root = tree.root();
            index_bytes.extend_from_slice(&root);
            (Some(tree), root, None)
        };
        let registration_digest = hash::hash256(0x1001, &index_bytes);
        let verifier = Verifier {
            common: common.clone(),
            parameters,
            constants_root,
            constants_namespace,
            registration_digest,
            fixed_coefficients,
        };
        Ok(Self {
            data,
            constants,
            constants_tree,
            verifier,
        })
    }

    pub fn verifier(&self) -> &Verifier {
        &self.verifier
    }

    pub fn prove(&self, inputs: PartialWitness<F>) -> Result<Proof> {
        let common = &self.data.common;
        let n = common.degree();
        let params = &self.verifier.parameters;
        let mut nonce = [0u8; 32];
        OsRng.fill_bytes(&mut nonce);
        let partition = generate_partial_witness(inputs, &self.data.prover_only, common)?;
        let public_inputs = partition.get_targets(&self.data.prover_only.public_inputs);
        let public_hash = <C as GenericConfig<2>>::InnerHasher::hash_no_pad(&public_inputs);
        let witness = partition.full_witness();
        let wire_values: Vec<_> = witness
            .wire_values
            .into_iter()
            .map(PolynomialValues::new)
            .collect();
        let wires: Vec<_> = wire_values.par_iter().map(|p| p.clone().ifft()).collect();
        let mut transcript =
            Transcript::new(self.verifier.registration_digest, nonce, &public_inputs);
        let wires_tree = polynomial_tree(&self.verifier, nonce, 1, &wires, true);
        transcript.append(ROLE_WIRES, &wires_tree.root());
        let (beta, gamma) = permutation_challenges(&mut transcript)?;
        let accumulator_values = algebra::accumulators(
            common,
            &wire_values,
            &self.data.prover_only.sigmas,
            &self.data.prover_only.subgroup,
            beta,
            gamma,
        )?;
        drop(wire_values);
        let accumulators: Vec<_> = accumulator_values
            .into_par_iter()
            .map(|p| p.ifft())
            .collect();
        let accumulator_tree = polynomial_tree(&self.verifier, nonce, 2, &accumulators, true);
        transcript.append(ROLE_PERMUTATION, &accumulator_tree.root());
        let quotient_challenges = quotient_challenges(&mut transcript)?;
        let quotients = algebra::quotient_polynomials(
            common,
            &self.constants,
            &wires,
            &accumulators,
            &public_hash,
            beta,
            gamma,
            quotient_challenges,
        )?;
        let mut chunks =
            algebra::masked_quotient_chunks_with_overlap(&quotients, n, params.overlap())?;
        ensure!(chunks.len() == 18, "invalid quotient chunk count");
        let degrees = params.degree_schedule(n)?;
        chunks.push(PolynomialCoeffs::new(F::rand_vec(degrees[0])));
        chunks.push(PolynomialCoeffs::new(F::rand_vec(degrees[0])));
        let quotient_tree = polynomial_tree(&self.verifier, nonce, 3, &chunks, true);
        transcript.append(ROLE_QUOTIENT, &quotient_tree.root());
        let zeta = deep_challenge(&mut transcript, common.degree_bits(), params.rate_bits)?;
        let g_zeta = zeta * E::from(F::primitive_root_of_unity(common.degree_bits()));
        let raw: Vec<&PolynomialCoeffs<F>> = self
            .constants
            .iter()
            .chain(&wires)
            .chain(&accumulators)
            .chain(chunks[..18].iter())
            .collect();
        let mut openings: Vec<E> = raw.iter().map(|p| evaluate_extension(p, zeta)).collect();
        openings.push(evaluate_extension(&accumulators[0], g_zeta));
        openings.push(evaluate_extension(&accumulators[1], g_zeta));
        append_extensions(&mut transcript, ROLE_OPENINGS, &openings);
        let batch = batch_challenges(&mut transcript, &params.batching)?;
        let aggregate = match &batch {
            BatchChallenges::Powers(alpha) => batch_polynomial(
                &raw,
                &chunks[18..],
                &openings,
                zeta,
                g_zeta,
                self.constants.len() + wires.len(),
                *alpha,
                n,
            ),
            BatchChallenges::Affine { levels, mask } => affine::batch_polynomial(
                &raw,
                &chunks[18..],
                &openings,
                zeta,
                g_zeta,
                self.constants.len() + wires.len(),
                levels,
                *mask,
            ),
        };
        let (fri_trees, final_coefficients) =
            fri::commit(&self.verifier, nonce, aggregate, &mut transcript)?;
        let work = transcript
            .grind(params.work_bits)
            .map_err(|_| anyhow::anyhow!("terminal work search exhausted"))?;
        transcript.append(ROLE_WORK, &work.to_le_bytes());
        let log_size = common.degree_bits() + params.rate_bits;
        let trees = [&wires_tree, &accumulator_tree, &quotient_tree];
        let indices: Vec<_> = (0..params.queries)
            .map(|query| transcript.query_index(query as u32, log_size as u32))
            .collect();
        let fixed_rows = if self.verifier.derives_fixed() {
            self.verifier.fixed_rows(&indices)
        } else {
            Vec::new()
        };
        let queries = indices
            .into_iter()
            .enumerate()
            .map(|(query, index)| {
                let initial = InitialQuery {
                    values: core::array::from_fn(|tree| {
                        if tree > 0 {
                            trees[tree - 1].row(index).to_vec()
                        } else if let Some(fixed) = &self.constants_tree {
                            fixed.row(index).to_vec()
                        } else {
                            fixed_rows[query].clone()
                        }
                    }),
                    paths: core::array::from_fn(|tree| {
                        if tree > 0 {
                            trees[tree - 1].path(index)
                        } else if let Some(fixed) = &self.constants_tree {
                            fixed.path(index)
                        } else {
                            Vec::new()
                        }
                    }),
                };
                let mut current = index;
                let folds = fri_trees
                    .iter()
                    .zip(&params.folds)
                    .map(|(tree, &bits)| {
                        current >>= bits;
                        FoldQuery {
                            values: decode_extension_row(tree.row(current)),
                            path: tree.path(current),
                        }
                    })
                    .collect();
                Query { initial, folds }
            })
            .collect();
        Ok(Proof {
            nonce,
            public_inputs,
            roots: [
                wires_tree.root(),
                accumulator_tree.root(),
                quotient_tree.root(),
            ],
            openings,
            fri_roots: fri_trees.iter().map(MerkleTree::root).collect(),
            final_coefficients,
            work,
            queries,
        })
    }
}

impl Verifier {
    pub fn common(&self) -> &CommonCircuitData<F, 2> {
        &self.common
    }

    pub fn parameters(&self) -> &Parameters {
        &self.parameters
    }

    /// Identifier computed from this verifier's immutable registration data.
    pub fn registration_digest(&self) -> &[u8; 32] {
        &self.registration_digest
    }

    pub fn fixed_coefficient_bytes(&self) -> usize {
        self.fixed_coefficients.as_ref().map_or(0, |polys| {
            polys.len() * self.common.degree() * core::mem::size_of::<u64>()
        })
    }

    fn derives_fixed(&self) -> bool {
        self.parameters.fixed_columns == FixedColumns::Derived
    }

    fn fixed_openings(&self, zeta: E) -> Vec<E> {
        self.fixed_coefficients
            .as_ref()
            .expect("registered fixed polynomials")
            .iter()
            .map(|poly| evaluate_extension(poly, zeta))
            .collect()
    }

    fn fixed_rows(&self, indices: &[usize]) -> Vec<Vec<F>> {
        let polynomials = self
            .fixed_coefficients
            .as_ref()
            .expect("registered fixed polynomials");
        let mut unique = indices.to_vec();
        unique.sort_unstable();
        unique.dedup();
        let log_size = self.common.degree_bits() + self.parameters.rate_bits;
        let generator = F::primitive_root_of_unity(log_size);
        let points: Vec<F> = unique
            .iter()
            .map(|&index| {
                F::MULTIPLICATIVE_GROUP_GENERATOR
                    * generator.exp_u64(reverse_bits(index, log_size) as u64)
            })
            .collect();
        macro_rules! dispatch {
            ($($count:literal),*) => {
                match points.len() {
                    0 => Vec::new(),
                    $($count => evaluate_fixed_rows::<$count>(polynomials, &points),)*
                    _ => unreachable!("validated query budget"),
                }
            }
        }
        let rows = dispatch!(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        if unique == indices {
            rows
        } else {
            indices
                .iter()
                .map(|index| rows[unique.binary_search(index).unwrap()].clone())
                .collect()
        }
    }

    fn validate_fixed(&self, proof: &Proof, ch: &Challenges) -> Result<()> {
        if !self.derives_fixed() {
            return Ok(());
        }
        let fixed = self.fixed_openings(ch.zeta);
        ensure!(
            proof.openings.get(..fixed.len()) == Some(fixed.as_slice()),
            "fixed opening mismatch"
        );
        let rows = self.fixed_rows(&ch.indices);
        for (query, row) in proof.queries.iter().zip(rows) {
            ensure!(query.initial.values[0] == row, "fixed query mismatch");
            ensure!(
                query.initial.paths[0].is_empty(),
                "derived fixed path must be empty"
            );
        }
        Ok(())
    }

    /// Decode and verify a packet against the caller's authenticated registration
    /// and expected public inputs. Decoding alone is not proof acceptance.
    pub fn verify_bytes(&self, bytes: &[u8], expected_public_inputs: &[F]) -> Result<()> {
        let (proof, ch) = Proof::decode_with_challenges(bytes, self, expected_public_inputs)?;
        self.verify_prepared(&proof, expected_public_inputs, &ch)
    }

    pub fn verify(&self, proof: &Proof, expected_public_inputs: &[F]) -> Result<()> {
        let ch = self.challenges(proof)?;
        self.validate_fixed(proof, &ch)?;
        self.verify_prepared(proof, expected_public_inputs, &ch)
    }

    // Call only after fixed values are derived by the decoder or checked against
    // the registration. Keeping this private prevents untrusted prepared data.
    fn verify_prepared(
        &self,
        proof: &Proof,
        expected_public_inputs: &[F],
        ch: &Challenges,
    ) -> Result<()> {
        algebra::validate_common(&self.common)?;
        ensure!(
            proof.public_inputs == expected_public_inputs,
            "unexpected public inputs"
        );
        ensure!(
            proof.public_inputs.len() == self.common.num_public_inputs,
            "public input length"
        );
        let nc = self.common.num_constants;
        let cs = nc + 37;
        let wire = cs..cs + 135;
        let accum = cs + 135..cs + 145;
        let quotient = cs + 145..cs + 163;
        let raw_count = quotient.end;
        let public_hash = <C as GenericConfig<2>>::InnerHasher::hash_no_pad(&proof.public_inputs);
        let residuals = algebra::eval_constraints(
            &self.common,
            ch.zeta,
            EvaluationVars {
                local_constants: &proof.openings[..nc],
                local_wires: &proof.openings[wire],
                public_inputs_hash: &public_hash,
            },
            &proof.openings[nc..cs],
            &proof.openings[accum],
            [proof.openings[raw_count], proof.openings[raw_count + 1]],
            ch.beta,
            ch.gamma,
            ch.quotient,
        );
        let zh = ch.zeta.exp_u64(self.common.degree() as u64) - E::ONE;
        for i in 0..2 {
            let start = quotient.start + 9 * i;
            let value = algebra::reconstruct_quotient_with_overlap(
                &proof.openings[start..start + 9],
                self.common.degree(),
                ch.zeta,
                self.parameters.overlap(),
            );
            ensure!(residuals[i] == zh * value, "quotient identity {i}");
        }
        fri::verify_queries(self, proof, ch)
    }

    fn challenges(&self, proof: &Proof) -> Result<Challenges> {
        let prefix = self.prefix(proof.nonce, &proof.public_inputs, &proof.roots)?;
        self.finish_challenges(proof, prefix)
    }

    fn prefix(
        &self,
        nonce: [u8; 32],
        public_inputs: &[F],
        roots: &[Digest; 3],
    ) -> Result<PrefixChallenges> {
        let params = &self.parameters;
        params.validate(self.common.degree_bits())?;
        ensure!(
            public_inputs.len() == self.common.num_public_inputs,
            "public input length"
        );
        let mut transcript = Transcript::new(self.registration_digest, nonce, public_inputs);
        transcript.append(ROLE_WIRES, &roots[0]);
        let (beta, gamma) = permutation_challenges(&mut transcript)?;
        transcript.append(ROLE_PERMUTATION, &roots[1]);
        let quotient = quotient_challenges(&mut transcript)?;
        transcript.append(ROLE_QUOTIENT, &roots[2]);
        let zeta = deep_challenge(&mut transcript, self.common.degree_bits(), params.rate_bits)?;
        Ok(PrefixChallenges {
            transcript,
            beta,
            gamma,
            quotient,
            zeta,
        })
    }

    fn finish_challenges(&self, proof: &Proof, prefix: PrefixChallenges) -> Result<Challenges> {
        let params = &self.parameters;
        params.validate(self.common.degree_bits())?;
        ensure!(
            proof.openings.len() == self.common.num_constants + 202,
            "opening count"
        );
        ensure!(
            proof.fri_roots.len() == params.folds.len(),
            "FRI root count"
        );
        ensure!(proof.queries.len() == params.queries, "query count");
        ensure!(
            proof.final_coefficients.len()
                == *params
                    .degree_schedule(self.common.degree())?
                    .last()
                    .unwrap(),
            "final coefficient count"
        );
        let PrefixChallenges {
            mut transcript,
            beta,
            gamma,
            quotient,
            zeta,
        } = prefix;
        append_extensions(&mut transcript, ROLE_OPENINGS, &proof.openings);
        let batch = batch_challenges(&mut transcript, &params.batching)?;
        let folds = proof
            .fri_roots
            .iter()
            .enumerate()
            .map(|(i, root)| {
                transcript.append(ROLE_FRI_ROOT, root);
                fold_challenges(&mut transcript, &params.batching, i, params.folds[i])
            })
            .collect::<Result<Vec<_>>>()?;
        append_extensions(&mut transcript, ROLE_FINAL, &proof.final_coefficients);
        ensure!(
            transcript.verify_work(params.work_bits, proof.work),
            "invalid work"
        );
        transcript.append(ROLE_WORK, &proof.work.to_le_bytes());
        let log_size = self.common.degree_bits() + params.rate_bits;
        let indices = (0..params.queries)
            .map(|i| transcript.query_index(i as u32, log_size as u32))
            .collect();
        Ok(Challenges {
            beta,
            gamma,
            quotient,
            zeta,
            batch,
            folds,
            indices,
        })
    }

    fn tree_context(&self, nonce: [u8; 32], tree_id: u32) -> TreeContext {
        if tree_id == 0 {
            TreeContext {
                namespace: self.constants_namespace,
                nonce: NONCE_ZERO,
                tree_id,
            }
        } else {
            TreeContext {
                namespace: self.registration_digest,
                nonce,
                tree_id,
            }
        }
    }

    fn widths(&self) -> [usize; 4] {
        [self.common.num_constants + 37, 139, 14, 24]
    }
}

fn polynomial_tree(
    verifier: &Verifier,
    nonce: [u8; 32],
    id: u32,
    polynomials: &[PolynomialCoeffs<F>],
    salt: bool,
) -> MerkleTree {
    let size = verifier.common.degree() << verifier.parameters.rate_bits;
    let log_size = log2_strict(size);
    let columns: Vec<_> = polynomials
        .par_iter()
        .map(|p| evaluate_on_domain(p, size, F::MULTIPLICATIVE_GROUP_GENERATOR).values)
        .collect();
    let width = columns.len();
    let mut rows = vec![F::ZERO; size * width];
    rows.par_chunks_mut(width)
        .enumerate()
        .for_each(|(index, row)| {
            let natural = reverse_bits(index, log_size);
            for j in 0..width {
                row[j] = columns[j][natural];
            }
        });
    drop(columns);
    MerkleTree::new(verifier.tree_context(nonce, id), width, rows, salt)
}

fn evaluate_on_domain<T: Field>(
    polynomial: &PolynomialCoeffs<T>,
    size: usize,
    shift: T,
) -> PolynomialValues<T> {
    assert!(size.is_power_of_two() && !polynomial.coeffs.is_empty() && polynomial.len() <= size);
    let mut shifted = vec![T::ZERO; size];
    for ((dst, &coefficient), power) in shifted
        .iter_mut()
        .zip(&polynomial.coeffs)
        .zip(shift.powers())
    {
        *dst = coefficient * power;
    }
    let occupied = polynomial.len().next_power_of_two();
    let zero_factor = log2_strict(size) - log2_strict(occupied);
    PolynomialCoeffs::new(shifted).fft_with_options(Some(zero_factor), None)
}

fn append_extensions(transcript: &mut Transcript, role: u32, values: &[E]) {
    let flat: Vec<F> = values.iter().flat_map(|v| v.0).collect();
    transcript.append_fields(role, &flat);
}

fn extension_challenge(transcript: &mut Transcript, role: u32, coordinate: u32) -> Result<E> {
    let value = transcript
        .challenge_extension(role, coordinate)
        .map_err(|_| anyhow::anyhow!("field challenge exhausted"))?;
    append_extensions(transcript, role + 1000, &[value]);
    Ok(value)
}

fn batch_challenges(transcript: &mut Transcript, batching: &Batching) -> Result<BatchChallenges> {
    if *batching == Batching::Powers {
        return Ok(BatchChallenges::Powers(extension_challenge(
            transcript, ROLE_BATCH, 0,
        )?));
    }
    // One canonical prefix fixes all received words before these independent
    // draws. Each equal-degree level shares its triple across all pairs.
    let mut levels = [[E::ZERO; 3]; 9];
    for (i, triple) in levels.iter_mut().enumerate() {
        for (j, value) in triple.iter_mut().enumerate() {
            *value = transcript.challenge_extension(ROLE_BATCH, (3 * i + j) as u32)?;
        }
    }
    let mask = [
        transcript.challenge_extension(ROLE_BATCH, 27)?,
        transcript.challenge_extension(ROLE_BATCH, 28)?,
    ];
    let flat: Vec<E> = levels.iter().flatten().copied().chain(mask).collect();
    append_extensions(transcript, ROLE_BATCH + 1000, &flat);
    Ok(BatchChallenges::Affine { levels, mask })
}

fn fold_challenges(
    transcript: &mut Transcript,
    batching: &Batching,
    round: usize,
    bits: usize,
) -> Result<FoldChallenges> {
    if *batching == Batching::Powers {
        return Ok(FoldChallenges::Powers(extension_challenge(
            transcript,
            ROLE_FOLD,
            round as u32,
        )?));
    }
    let mut levels = vec![[E::ZERO; 3]; bits];
    for (i, triple) in levels.iter_mut().enumerate() {
        for (j, value) in triple.iter_mut().enumerate() {
            *value = transcript.challenge_extension(ROLE_FOLD, (32 * round + 3 * i + j) as u32)?;
        }
    }
    let flat: Vec<E> = levels.iter().flatten().copied().collect();
    append_extensions(transcript, ROLE_FOLD + 1000, &flat);
    Ok(FoldChallenges::Affine(levels))
}

fn permutation_challenges(transcript: &mut Transcript) -> Result<(E, E)> {
    let beta = extension_challenge(transcript, ROLE_PERM_CHALLENGE, 0)?;
    let gamma = extension_challenge(transcript, ROLE_PERM_CHALLENGE, 1)?;
    Ok((beta, gamma))
}

fn quotient_challenges(transcript: &mut Transcript) -> Result<[F; 2]> {
    let values = [
        transcript.challenge_base(ROLE_QUOTIENT_CHALLENGE, 0),
        transcript.challenge_base(ROLE_QUOTIENT_CHALLENGE, 1),
    ];
    let values = [
        values[0].map_err(|_| anyhow::anyhow!("field challenge exhausted"))?,
        values[1].map_err(|_| anyhow::anyhow!("field challenge exhausted"))?,
    ];
    transcript.append_fields(ROLE_QUOTIENT_CHALLENGE + 1000, &values);
    Ok(values)
}

fn deep_challenge(transcript: &mut Transcript, degree_bits: usize, rate_bits: usize) -> Result<E> {
    let log_lde = degree_bits + rate_bits;
    let shift_power = E::from(F::MULTIPLICATIVE_GROUP_GENERATOR.exp_power_of_2(log_lde));
    for counter in 0..8 {
        let value = transcript
            .challenge_extension_at(ROLE_DEEP, 0, counter)
            .map_err(|_| anyhow::anyhow!("field challenge exhausted"))?;
        if value.exp_power_of_2(degree_bits) != E::ONE
            && value.exp_power_of_2(log_lde) != shift_power
        {
            append_extensions(transcript, ROLE_DEEP + 1000, &[value]);
            return Ok(value);
        }
    }
    anyhow::bail!("DEEP challenge exhausted")
}

fn evaluate_extension(poly: &PolynomialCoeffs<F>, point: E) -> E {
    let mut coefficients = poly.coeffs.iter().rev();
    let Some(&leading) = coefficients.next() else {
        return E::ZERO;
    };
    coefficients.fold(E::from(leading), |sum, &x| sum * point + E::from(x))
}

fn evaluate_fixed_rows<const N: usize>(
    polynomials: &[PolynomialCoeffs<F>],
    points: &[F],
) -> Vec<Vec<F>> {
    let points: &[F; N] = points.try_into().expect("fixed evaluation batch width");
    let mut rows = vec![vec![F::ZERO; polynomials.len()]; N];
    for (column, polynomial) in polynomials.iter().enumerate() {
        let mut coefficients = polynomial.coeffs.iter().rev();
        let leading = *coefficients.next().expect("nonempty registered polynomial");
        let mut values = [leading; N];
        for &coefficient in coefficients {
            for j in 0..N {
                values[j] = values[j] * points[j] + coefficient;
            }
        }
        for j in 0..N {
            rows[j][column] = values[j];
        }
    }
    rows
}

fn decode_extension_row(values: &[F]) -> Vec<E> {
    values
        .chunks_exact(2)
        .map(|p| E::from_basefield_array([p[0], p[1]]))
        .collect()
}

fn batch_polynomial(
    raw: &[&PolynomialCoeffs<F>],
    mask: &[PolynomialCoeffs<F>],
    openings: &[E],
    zeta: E,
    g_zeta: E,
    accumulator_start: usize,
    alpha: E,
    n: usize,
) -> PolynomialCoeffs<E> {
    let mut out: Vec<E> = (0..n)
        .map(|i| E::from_basefield_array([mask[0].coeffs[i], mask[1].coeffs[i]]))
        .collect();
    let mut weight = alpha;
    for poly in raw {
        for (dst, &coefficient) in out.iter_mut().zip(&poly.coeffs) {
            *dst += weight * E::from(coefficient);
        }
        weight *= alpha;
    }
    for i in 0..openings.len() {
        let (poly, point) = if i < raw.len() {
            (raw[i], zeta)
        } else {
            (raw[accumulator_start + i - raw.len()], g_zeta)
        };
        let mut carry = E::ZERO;
        for j in (1..n).rev() {
            carry = E::from(poly.coeffs[j]) + point * carry;
            out[j - 1] += weight * carry;
        }
        debug_assert_eq!(E::from(poly.coeffs[0]) + point * carry, openings[i]);
        weight *= alpha;
    }
    PolynomialCoeffs::new(out)
}

fn batch_value(
    verifier: &Verifier,
    proof: &Proof,
    ch: &Challenges,
    query: &InitialQuery,
    x: F,
) -> E {
    let cs = verifier.common.num_constants + 37;
    let raw: Vec<F> = query.values[0][..cs]
        .iter()
        .chain(&query.values[1][..135])
        .chain(&query.values[2][..10])
        .chain(&query.values[3][..18])
        .copied()
        .collect();
    let mask = E::from_basefield_array([query.values[3][18], query.values[3][19]]);
    let gzeta = ch.zeta * E::from(F::primitive_root_of_unity(verifier.common.degree_bits()));
    let alpha = match &ch.batch {
        BatchChallenges::Affine { levels, mask: last } => {
            return affine::batch_value(
                &raw,
                mask,
                &proof.openings,
                ch.zeta,
                gzeta,
                cs + 135,
                x,
                levels,
                *last,
            )
        }
        BatchChallenges::Powers(alpha) => *alpha,
    };
    let x = E::from(x);
    let mut value = mask;
    let mut weight = alpha;
    for &raw_value in &raw {
        value += weight * E::from(raw_value);
        weight *= alpha;
    }
    let inv_zeta = (x - ch.zeta).inverse();
    for (i, &raw_value) in raw.iter().enumerate() {
        value += weight * (E::from(raw_value) - proof.openings[i]) * inv_zeta;
        weight *= alpha;
    }
    let inv_gzeta = (x - gzeta).inverse();
    for i in 0..2 {
        value += weight * (E::from(raw[cs + 135 + i]) - proof.openings[raw.len() + i]) * inv_gzeta;
        weight *= alpha;
    }
    value
}

#[cfg(test)]
mod tests;
