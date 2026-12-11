//! Compact proof payload for a registered terminal verifier.
//!
//! All lengths come from the verifier or the transcript-derived query positions.
//! Integers use little-endian encoding. The statement belongs to the caller.

use std::collections::BTreeMap;
use std::mem::size_of;

use anyhow::{anyhow, ensure, Result};

use super::fri::fold_evaluation;
use super::hash::{hash_leaf, hash_node, Digest, TreeContext};
use super::{
    batch_value, reverse_bits, Challenges, FoldQuery, InitialQuery, Proof, Query, Verifier, E, F,
};
use crate::field::extension::FieldExtension;
use crate::field::types::{Field, Field64, PrimeField64};

struct Reader<'a> {
    remaining: &'a [u8],
}

impl<'a> Reader<'a> {
    fn take(&mut self, count: usize) -> Result<&'a [u8]> {
        ensure!(count <= self.remaining.len(), "truncated terminal proof");
        let (head, tail) = self.remaining.split_at(count);
        self.remaining = tail;
        Ok(head)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        Ok(self.take(N)?.try_into().unwrap())
    }

    fn words(&mut self, count: usize, width: usize) -> Result<&'a [u8]> {
        let len = count
            .checked_mul(width)
            .ok_or_else(|| anyhow!("terminal proof size overflow"))?;
        self.take(len)
    }

    fn fields(&mut self, count: usize) -> Result<Vec<F>> {
        self.words(count, 8)?
            .chunks_exact(8)
            .map(read_field)
            .collect()
    }

    fn extensions(&mut self, count: usize) -> Result<Vec<E>> {
        self.words(count, 16)?
            .chunks_exact(16)
            .map(|word| {
                Ok(E::from_basefield_array([
                    read_field(&word[..8])?,
                    read_field(&word[8..])?,
                ]))
            })
            .collect()
    }
}

fn read_field(bytes: &[u8]) -> Result<F> {
    let value = u64::from_le_bytes(bytes.try_into().unwrap());
    ensure!(value < F::ORDER, "noncanonical terminal field value");
    Ok(F::from_canonical_u64(value))
}

fn write_fields(bytes: &mut Vec<u8>, fields: &[F]) {
    for &field in fields {
        bytes.extend_from_slice(&field.to_canonical_u64().to_le_bytes());
    }
}

fn write_extensions(bytes: &mut Vec<u8>, extensions: &[E]) {
    for &extension in extensions {
        write_fields(bytes, &extension.0);
    }
}

struct Group {
    index: usize,
    queries: Vec<usize>,
}

/// Groups are ordered by leaf position. Within a group, the first transcript
/// query supplies the value omitted from that leaf's FRI block.
fn groups(indices: &[usize], shift: usize) -> Vec<Group> {
    let mut by_leaf: BTreeMap<_, Vec<_>> = BTreeMap::new();
    for (query, &position) in indices.iter().enumerate() {
        by_leaf.entry(position >> shift).or_default().push(query);
    }
    by_leaf
        .into_iter()
        .map(|(index, queries)| Group { index, queries })
        .collect()
}

fn write_frontier<'a>(
    bytes: &mut Vec<u8>,
    groups: &[Group],
    height: usize,
    path: impl Fn(usize) -> &'a [Digest],
) {
    let mut nodes: Vec<_> = groups.iter().map(|g| (g.index, g.queries[0])).collect();
    for level in 0..height {
        for &(index, representative) in &nodes {
            if nodes
                .binary_search_by_key(&(index ^ 1), |&(node, _)| node)
                .is_err()
            {
                bytes.extend_from_slice(&path(representative)[level]);
            }
        }
        for (index, _) in &mut nodes {
            *index >>= 1;
        }
        nodes.dedup_by_key(|(index, _)| *index);
    }
}

fn read_frontier(
    reader: &mut Reader<'_>,
    context: TreeContext,
    root: Digest,
    height: usize,
    leaves: impl Iterator<Item = (usize, Digest)>,
    groups: &[Group],
) -> Result<Vec<Vec<Digest>>> {
    let mut levels = Vec::with_capacity(height);
    let mut nodes: BTreeMap<_, _> = leaves.collect();
    for level in 0..height {
        let mut frontier = Vec::new();
        for &index in nodes.keys() {
            let sibling = index ^ 1;
            if !nodes.contains_key(&sibling) {
                frontier.push((sibling, reader.array()?));
            }
        }
        nodes.extend(frontier);
        let parents = nodes
            .iter()
            .filter(|&(&index, _)| index & 1 == 0)
            .map(|(&index, left)| {
                let parent = index >> 1;
                (
                    parent,
                    hash_node(context, level + 1, parent, left, &nodes[&(index + 1)]),
                )
            })
            .collect();
        levels.push(nodes);
        nodes = parents;
    }
    ensure!(
        nodes.len() == 1 && nodes.get(&0) == Some(&root),
        "invalid terminal Merkle frontier"
    );
    Ok(groups
        .iter()
        .map(|group| {
            levels
                .iter()
                .enumerate()
                .map(|(level, nodes)| nodes[&((group.index >> level) ^ 1)])
                .collect()
        })
        .collect())
}

fn empty_query() -> Query {
    Query {
        initial: InitialQuery {
            values: core::array::from_fn(|_| Vec::new()),
            paths: core::array::from_fn(|_| Vec::new()),
        },
        folds: Vec::new(),
    }
}

/// For a cap of one root, a level with `k` occupied nodes and `p`
/// occupied parents contributes `2p - k` sibling digests. Summing over
/// levels gives twice the occupied root count plus the occupied interior
/// count minus the opened leaf count. The maximum is attained by spreading
/// the openings across distinct penultimate nodes wherever possible.
fn max_frontier(height: usize, queries: usize) -> usize {
    if height == 0 || queries == 0 {
        return 0;
    }
    let distinct = queries.min(1 << (height - 1));
    2 + (1..height)
        .map(|depth| distinct.min(1 << depth))
        .sum::<usize>()
        - distinct
}

impl Verifier {
    /// Upper bound in bytes for the compact proof payload for this registration.
    /// The statement and any surrounding application envelope travel separately.
    pub fn payload_upper_bound(&self) -> Result<usize> {
        let params = &self.parameters;
        let degree_bits = self.common.degree_bits();
        ensure!(
            degree_bits <= 32 && params.rate_bits <= 32,
            "invalid LDE domain"
        );
        params.validate(degree_bits)?;
        let mut height = degree_bits + params.rate_bits;
        ensure!(
            height < usize::BITS as usize,
            "terminal domain exceeds platform width"
        );

        let field_bytes = size_of::<u64>() as u128;
        let extension_bytes = 2 * field_bytes;
        let digest_bytes = size_of::<Digest>() as u128;
        let queries = params.queries;
        let folds = &params.folds;
        let first_tree = usize::from(self.derives_fixed());
        let widths = self.widths();
        let opening_count =
            self.common.num_constants as u128 + 202 - (first_tree * widths[0]) as u128;
        let fixed = 32
            + (3 + folds.len() as u128) * digest_bytes
            + opening_count * extension_bytes
            + field_bytes;
        let initial_width = widths[first_tree..]
            .iter()
            .map(|&width| width as u128)
            .sum::<u128>();
        let initial_values = queries.min(1 << height) as u128 * initial_width * field_bytes;
        let initial_frontier = (widths.len() - first_tree) as u128
            * max_frontier(height, queries) as u128
            * digest_bytes;

        let mut fold_bytes = 0;
        for &bits in folds {
            height -= bits;
            let rows = queries.min(1 << height) as u128;
            let transmitted = (1u128 << bits) - 1;
            fold_bytes += rows * transmitted * extension_bytes
                + max_frontier(height, queries) as u128 * digest_bytes;
        }
        let degree_schedule = params.degree_schedule(self.common.degree())?;
        let final_coefficients = *degree_schedule.last().unwrap() as u128 * extension_bytes;
        (fixed + initial_values + initial_frontier + fold_bytes + final_coefficients)
            .try_into()
            .map_err(|_| anyhow!("terminal proof size overflow"))
    }
}

impl Proof {
    /// Encode the payload for the supplied registration. The public inputs are
    /// bound by the transcript and supplied separately when decoding.
    pub fn to_bytes(&self, verifier: &Verifier) -> Result<Vec<u8>> {
        let ch = verifier.challenges(self)?;
        verifier.validate_fixed(self, &ch)?;
        verifier.verify_prepared(self, &self.public_inputs, &ch)?;
        let log_size = verifier.common.degree_bits() + verifier.parameters.rate_bits;
        let first_tree = usize::from(verifier.derives_fixed());
        let opening_offset = first_tree * verifier.widths()[0];

        let mut bytes = Vec::new();
        bytes.extend_from_slice(&self.nonce);
        for root in &self.roots {
            bytes.extend_from_slice(root);
        }
        write_extensions(&mut bytes, &self.openings[opening_offset..]);
        for root in &self.fri_roots {
            bytes.extend_from_slice(root);
        }
        write_extensions(&mut bytes, &self.final_coefficients);
        bytes.extend_from_slice(&self.work.to_le_bytes());

        let initial = groups(&ch.indices, 0);
        for tree in first_tree..4 {
            for group in &initial {
                let query = &self.queries[group.queries[0]].initial;
                for &other in &group.queries[1..] {
                    let other = &self.queries[other].initial;
                    ensure!(
                        other.values[tree] == query.values[tree]
                            && other.paths[tree] == query.paths[tree],
                        "inconsistent duplicate terminal initial query"
                    );
                }
                write_fields(&mut bytes, &query.values[tree]);
            }
            write_frontier(&mut bytes, &initial, log_size, |query| {
                &self.queries[query].initial.paths[tree]
            });
        }

        let mut shift = 0;
        for (round, &bits) in verifier.parameters.folds.iter().enumerate() {
            let previous_shift = shift;
            shift += bits;
            let arity = 1 << bits;
            let folded = groups(&ch.indices, shift);
            for group in &folded {
                let representative = group.queries[0];
                let query = &self.queries[representative].folds[round];
                for &other in &group.queries[1..] {
                    let other = &self.queries[other].folds[round];
                    ensure!(
                        other.values == query.values && other.path == query.path,
                        "inconsistent duplicate terminal fold query"
                    );
                }
                let omit = (ch.indices[representative] >> previous_shift) & (arity - 1);
                write_extensions(&mut bytes, &query.values[..omit]);
                write_extensions(&mut bytes, &query.values[omit + 1..]);
            }
            write_frontier(&mut bytes, &folded, log_size - shift, |query| {
                &self.queries[query].folds[round].path
            });
        }
        Ok(bytes)
    }

    /// Decode the compact payload and reconstruct the opened rows and their
    /// Merkle paths. Use `Verifier::verify` for the full proof checks.
    pub fn from_bytes(bytes: &[u8], verifier: &Verifier, public_inputs: &[F]) -> Result<Self> {
        Self::decode_with_challenges(bytes, verifier, public_inputs).map(|(proof, _)| proof)
    }

    pub(super) fn decode_with_challenges(
        bytes: &[u8],
        verifier: &Verifier,
        public_inputs: &[F],
    ) -> Result<(Self, Challenges)> {
        let params = &verifier.parameters;
        let common = &verifier.common;
        let degree_bits = common.degree_bits();
        params.validate(degree_bits)?;
        ensure!(
            public_inputs.len() == common.num_public_inputs,
            "public input length"
        );
        let log_size = degree_bits + params.rate_bits;
        ensure!(
            log_size < usize::BITS as usize,
            "terminal domain exceeds platform width"
        );

        let mut reader = Reader { remaining: bytes };
        let nonce = reader.array()?;
        let roots = [reader.array()?, reader.array()?, reader.array()?];
        let first_tree = usize::from(verifier.derives_fixed());
        let widths = verifier.widths();
        let opening_offset = first_tree * widths[0];
        let transmitted_openings =
            reader.extensions(common.num_constants + 202 - opening_offset)?;
        let fri_roots = (0..params.folds.len())
            .map(|_| reader.array())
            .collect::<Result<_>>()?;
        let degree_schedule = params.degree_schedule(common.degree())?;
        let final_coefficients = reader.extensions(*degree_schedule.last().unwrap())?;
        let work = u64::from_le_bytes(reader.array()?);
        let prefix = verifier.prefix(nonce, public_inputs, &roots)?;
        let openings = if verifier.derives_fixed() {
            let mut openings = verifier.fixed_openings(prefix.zeta);
            ensure!(openings.len() == opening_offset, "fixed opening width");
            openings.extend(transmitted_openings);
            openings
        } else {
            transmitted_openings
        };
        let mut proof = Self {
            nonce,
            public_inputs: public_inputs.to_vec(),
            roots,
            openings,
            fri_roots,
            final_coefficients,
            work,
            queries: (0..params.queries).map(|_| empty_query()).collect(),
        };
        let ch = verifier.finish_challenges(&proof, prefix)?;

        let initial = groups(&ch.indices, 0);
        let roots = [verifier.constants_root, roots[0], roots[1], roots[2]];
        for (tree, (width, root)) in widths.into_iter().zip(roots).enumerate().skip(first_tree) {
            let context = verifier.tree_context(nonce, tree as u32);
            let mut rows = Vec::with_capacity(initial.len());
            for _ in &initial {
                rows.push(reader.fields(width)?);
            }
            let leaves = initial
                .iter()
                .zip(&rows)
                .map(|(group, values)| (group.index, hash_leaf(context, group.index, values)));
            let paths = read_frontier(&mut reader, context, root, log_size, leaves, &initial)?;
            for ((group, values), path) in initial.iter().zip(rows).zip(paths) {
                for &query in &group.queries {
                    proof.queries[query].initial.values[tree] = values.clone();
                    proof.queries[query].initial.paths[tree] = path.clone();
                }
            }
        }
        if verifier.derives_fixed() {
            let indices: Vec<_> = initial.iter().map(|group| group.index).collect();
            let rows = verifier.fixed_rows(&indices);
            ensure!(rows.len() == initial.len(), "fixed query count");
            for (group, row) in initial.iter().zip(rows) {
                ensure!(row.len() == widths[0], "fixed query width");
                for &query in &group.queries {
                    proof.queries[query].initial.values[0] = row.clone();
                }
            }
        }

        let generator = F::primitive_root_of_unity(log_size);
        let mut points: Vec<_> = ch
            .indices
            .iter()
            .map(|&index| {
                F::MULTIPLICATIVE_GROUP_GENERATOR
                    * generator.exp_u64(reverse_bits(index, log_size) as u64)
            })
            .collect();
        let mut previous: Vec<_> = proof
            .queries
            .iter()
            .zip(&points)
            .map(|(query, &x)| batch_value(verifier, &proof, &ch, &query.initial, x))
            .collect();
        let mut shift = 0;
        for (round, &bits) in params.folds.iter().enumerate() {
            let previous_shift = shift;
            shift += bits;
            let arity = 1 << bits;
            let folded = groups(&ch.indices, shift);
            let context = verifier.tree_context(nonce, 4 + round as u32);
            let within = |query: usize| (ch.indices[query] >> previous_shift) & (arity - 1);
            let mut rows = Vec::with_capacity(folded.len());
            for group in &folded {
                let representative = group.queries[0];
                let mut values = reader.extensions(arity - 1)?;
                values.insert(within(representative), previous[representative]);
                rows.push(values);
            }
            let leaves = folded.iter().zip(&rows).map(|(group, values)| {
                let flat: Vec<F> = values.iter().flat_map(|value| value.0).collect();
                (group.index, hash_leaf(context, group.index, &flat))
            });
            let paths = read_frontier(
                &mut reader,
                context,
                proof.fri_roots[round],
                log_size - shift,
                leaves,
                &folded,
            )?;
            for ((group, values), path) in folded.iter().zip(rows).zip(paths) {
                for &query in &group.queries {
                    let slot = within(query);
                    ensure!(
                        values[slot] == previous[query],
                        "inconsistent terminal fold opening"
                    );
                    previous[query] =
                        fold_evaluation(points[query], slot, bits, &values, &ch.folds[round]);
                    points[query] = points[query].exp_u64(arity as u64);
                    proof.queries[query].folds.push(FoldQuery {
                        values: values.clone(),
                        path: path.clone(),
                    });
                }
            }
        }
        ensure!(
            reader.remaining.is_empty(),
            "trailing bytes in terminal proof"
        );
        Ok((proof, ch))
    }
}

#[cfg(test)]
mod tests {
    use super::max_frontier;

    #[test]
    fn frontier_bound_matches_exhaustive_small_trees() {
        for height in 0..=4 {
            let leaves = 1u32 << height;
            let mut maxima = vec![0; leaves as usize + 1];
            for mask in 1u32..(1u32 << leaves) {
                let mut occupied = mask;
                let mut frontier = 0;
                for level in 0..height {
                    let mut parents = 0;
                    for parent in 0..(leaves >> (level + 1)) {
                        let children = (occupied >> (2 * parent)) & 3;
                        if children.count_ones() == 1 {
                            frontier += 1;
                        }
                        if children != 0 {
                            parents |= 1 << parent;
                        }
                    }
                    occupied = parents;
                }
                let count = mask.count_ones() as usize;
                maxima[count] = frontier.max(maxima[count]);
            }
            let mut maximum = 0;
            for (queries, &frontier) in maxima.iter().enumerate() {
                maximum = maximum.max(frontier);
                assert_eq!(max_frontier(height, queries), maximum);
            }
        }
    }
}
