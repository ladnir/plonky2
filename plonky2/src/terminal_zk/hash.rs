use core::fmt;

use keccak_hash::keccak;
use plonky2_maybe_rayon::*;
use rand::rngs::OsRng;
use rand::RngCore;
use tiny_keccak::{Hasher, Keccak};

use super::{E, F};
use crate::field::extension::FieldExtension;
use crate::field::types::{Field, Field64, PrimeField64};

const PROFILE: &[u8] = b"plonky2/terminal-zk/size37/v1";
const SALT_WORDS: usize = 4;
const LEAF: u8 = 0;
const NODE: u8 = 1;
const REGISTRATION: u8 = 2;
const BASE_CHALLENGE: u8 = 3;
const EXTENSION_CHALLENGE: u8 = 4;
const WORK: u8 = 5;
const QUERY: u8 = 6;
const TREE_PREFIX_LEN: usize = PROFILE.len() + 1 + 32 + 32 + 4;

pub type Digest = [u8; 25];

#[derive(Clone, Copy, Debug)]
pub struct TreeContext {
    pub namespace: [u8; 32],
    pub nonce: [u8; 32],
    pub tree_id: u32,
}

impl TreeContext {
    pub const fn new(namespace: [u8; 32], nonce: [u8; 32], tree_id: u32) -> Self {
        Self {
            namespace,
            nonce,
            tree_id,
        }
    }

    fn prefix(self, role: u8) -> [u8; TREE_PREFIX_LEN] {
        let mut prefix = [0; TREE_PREFIX_LEN];
        let mut remaining = &mut prefix[..];
        for part in [
            PROFILE,
            &[role],
            &self.namespace,
            &self.nonce,
            &self.tree_id.to_le_bytes(),
        ] {
            let (dst, rest) = remaining.split_at_mut(part.len());
            dst.copy_from_slice(part);
            remaining = rest;
        }
        prefix
    }
}

fn write_fields(bytes: &mut Vec<u8>, values: &[F]) {
    bytes.reserve(8 * values.len());
    for value in values {
        bytes.extend_from_slice(&value.to_canonical_u64().to_le_bytes());
    }
}

fn leaf_buffer(ctx: TreeContext, width: usize) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(TREE_PREFIX_LEN + 16 + 8 * width);
    bytes.extend_from_slice(&ctx.prefix(LEAF));
    bytes.extend_from_slice(&(width as u64).to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    bytes
}

fn leaf_hash(bytes: &mut Vec<u8>, index: usize, values: &[F]) -> Digest {
    bytes.truncate(TREE_PREFIX_LEN + 16);
    bytes[TREE_PREFIX_LEN + 8..].copy_from_slice(&(index as u64).to_le_bytes());
    write_fields(bytes, values);
    keccak(bytes).as_bytes()[..25].try_into().unwrap()
}

fn node_hash(
    prefix: &[u8; TREE_PREFIX_LEN],
    level: usize,
    index: usize,
    left: &Digest,
    right: &Digest,
) -> Digest {
    let mut bytes = [0; TREE_PREFIX_LEN + 16 + 50];
    let (header, children) = bytes.split_at_mut(TREE_PREFIX_LEN + 16);
    header[..TREE_PREFIX_LEN].copy_from_slice(prefix);
    header[TREE_PREFIX_LEN..TREE_PREFIX_LEN + 8].copy_from_slice(&(level as u64).to_le_bytes());
    header[TREE_PREFIX_LEN + 8..].copy_from_slice(&(index as u64).to_le_bytes());
    children[..25].copy_from_slice(left);
    children[25..].copy_from_slice(right);
    keccak(bytes).as_bytes()[..25].try_into().unwrap()
}

pub(super) fn hash_leaf(ctx: TreeContext, index: usize, values: &[F]) -> Digest {
    leaf_hash(&mut leaf_buffer(ctx, values.len()), index, values)
}

pub(super) fn hash_node(
    ctx: TreeContext,
    level: usize,
    index: usize,
    left: &Digest,
    right: &Digest,
) -> Digest {
    node_hash(&ctx.prefix(NODE), level, index, left, right)
}

fn salt_rows(mut values: Vec<F>, width: usize, rows: usize) -> Vec<F> {
    // Buffer OS entropy to keep a kernel call out of the per-salt loop.
    let mut entropy = [0u8; 4096];
    let mut cursor = entropy.len();
    let mut rng = OsRng;
    let stride = width + SALT_WORDS;
    let salted_len = rows * stride;
    values.reserve_exact(salted_len - values.len());
    values.resize(salted_len, F::ZERO);
    // Expand each row in place, starting with the last row to preserve unread values.
    for row in (0..rows).rev() {
        values.copy_within(row * width..(row + 1) * width, row * stride);
        for salt in &mut values[row * stride + width..(row + 1) * stride] {
            loop {
                if cursor == entropy.len() {
                    rng.fill_bytes(&mut entropy);
                    cursor = 0;
                }
                let value = u64::from_le_bytes(entropy[cursor..cursor + 8].try_into().unwrap());
                cursor += 8;
                if value < F::ORDER {
                    *salt = F::from_canonical_u64(value);
                    break;
                }
            }
        }
    }
    values
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leaf_encoding_vector() {
        let ctx = TreeContext::new([1; 32], [2; 32], 3);
        let values = [F::from_canonical_u64(4), F::from_canonical_u64(5)];
        let mut encoded = b"plonky2/terminal-zk/size37/v1\x00".to_vec();
        encoded.extend_from_slice(&[1; 32]);
        encoded.extend_from_slice(&[2; 32]);
        encoded.extend_from_slice(&[3, 0, 0, 0]);
        encoded.extend_from_slice(&[2, 0, 0, 0, 0, 0, 0, 0]);
        encoded.extend_from_slice(&[6, 0, 0, 0, 0, 0, 0, 0]);
        encoded.extend_from_slice(&[4, 0, 0, 0, 0, 0, 0, 0]);
        encoded.extend_from_slice(&[5, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(
            leaf_hash(&mut leaf_buffer(ctx, values.len()), 6, &values),
            keccak(encoded).as_bytes()[..25],
        );
    }

    #[test]
    fn paths_bind_positions_and_context() {
        let ctx = TreeContext::new([1; 32], [2; 32], 3);
        let other = TreeContext::new([1; 32], [2; 32], 4);
        let values = (0..8).map(F::from_canonical_u64).collect::<Vec<_>>();
        let tree = MerkleTree::new(ctx, 2, values.clone(), true);
        for index in 0..4 {
            let row = tree.row(index);
            let mut path = tree.path(index);
            assert_eq!(row.len(), 6);
            assert_eq!(row[..2], values[index * 2..index * 2 + 2]);
            assert!(verify(ctx, tree.root(), index, row, &path, 2));
            assert!(!verify(other, tree.root(), index, row, &path, 2));
            assert!(!verify(ctx, tree.root(), index ^ 1, row, &path, 2));
            assert!(!verify(ctx, tree.root(), index + 4, row, &path, 2));
            assert!(!verify(ctx, tree.root(), index, &row[..2], &path, 2));
            path[0][0] ^= 1;
            assert!(!verify(ctx, tree.root(), index, row, &path, 2));
        }
    }

    #[test]
    fn challenge_prefix_binds_statement_and_rounds() {
        let transcript = Transcript::new([1; 32], [2; 32], &[F::ONE]);
        let mut next = transcript.clone();
        next.append(10, &[1, 2, 3]);
        let challenge = transcript.challenge_extension(11, 0).unwrap();
        assert_ne!(challenge, next.challenge_extension(11, 0).unwrap());
        assert_ne!(challenge, transcript.challenge_extension(11, 1).unwrap());
        assert_ne!(challenge, transcript.challenge_extension(12, 0).unwrap());
        assert_ne!(
            challenge,
            transcript.challenge_extension_at(11, 0, 1).unwrap()
        );
        for different in [
            Transcript::new([9; 32], [2; 32], &[F::ONE]),
            Transcript::new([1; 32], [9; 32], &[F::ONE]),
            Transcript::new([1; 32], [2; 32], &[F::ZERO]),
        ] {
            assert_ne!(challenge, different.challenge_extension(11, 0).unwrap());
        }

        let bits = 4;
        let work = next.grind(bits).unwrap();
        assert!(next.verify_work(bits, work));
        assert!((0..work).all(|index| !next.verify_work(bits, index)));
        assert!(!next.verify_work(bits, 128 << bits));
        assert_eq!(next.grind(64), Err(GrindingExhausted));
        next.append(12, &work.to_le_bytes());
        assert!(next.query_index(0, 12) < 1 << 12);
        assert_eq!(next.query_index(0, 0), 0);
    }
}

pub struct MerkleTree {
    values: Vec<F>,
    width: usize,
    levels: Vec<Vec<Digest>>,
}

impl fmt::Debug for MerkleTree {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("MerkleTree")
            .field("width", &self.width)
            .field("height", &(self.levels.len() - 1))
            .field("root", &self.root())
            .finish()
    }
}

impl MerkleTree {
    pub fn new(ctx: TreeContext, width: usize, values: Vec<F>, salt: bool) -> Self {
        assert!(width != 0 && values.len() % width == 0);
        let rows = values.len() / width;
        assert!(rows.is_power_of_two());
        let (values, width) = if salt {
            (salt_rows(values, width, rows), width + SALT_WORDS)
        } else {
            (values, width)
        };
        let mut leaves = vec![[0; 25]; rows];
        const BLOCK_ROWS: usize = 1024;
        leaves
            .par_chunks_mut(BLOCK_ROWS)
            .enumerate()
            .for_each(|(block, digests)| {
                let mut scratch = leaf_buffer(ctx, width);
                let start = block * BLOCK_ROWS;
                for (offset, digest) in digests.iter_mut().enumerate() {
                    let index = start + offset;
                    *digest = leaf_hash(
                        &mut scratch,
                        index,
                        &values[index * width..(index + 1) * width],
                    );
                }
            });
        let height = rows.trailing_zeros() as usize;
        let mut levels = Vec::with_capacity(height + 1);
        levels.push(leaves);
        let prefix = ctx.prefix(NODE);
        for level in 1..=height {
            let parents = levels[level - 1]
                .par_chunks_exact(2)
                .enumerate()
                .map(|(index, children)| {
                    node_hash(&prefix, level, index, &children[0], &children[1])
                })
                .collect();
            levels.push(parents);
        }
        Self {
            values,
            width,
            levels,
        }
    }

    pub fn root(&self) -> Digest {
        self.levels.last().unwrap()[0]
    }

    pub fn row(&self, index: usize) -> &[F] {
        &self.values[index * self.width..(index + 1) * self.width]
    }

    pub fn path(&self, mut index: usize) -> Vec<Digest> {
        assert!(index < self.levels[0].len());
        self.levels[..self.levels.len() - 1]
            .iter()
            .map(|level| {
                let sibling = level[index ^ 1];
                index >>= 1;
                sibling
            })
            .collect()
    }
}

pub fn verify(
    ctx: TreeContext,
    root: Digest,
    mut index: usize,
    leaf: &[F],
    path: &[Digest],
    height: usize,
) -> bool {
    if path.len() != height || height >= usize::BITS as usize || index >> height != 0 {
        return false;
    }
    let mut digest = hash_leaf(ctx, index, leaf);
    let prefix = ctx.prefix(NODE);
    for (level, sibling) in path.iter().enumerate() {
        let (left, right) = if index & 1 == 0 {
            (&digest, sibling)
        } else {
            (sibling, &digest)
        };
        index >>= 1;
        digest = node_hash(&prefix, level + 1, index, left, right);
    }
    root == digest
}

pub fn hash256(role: u32, bytes: &[u8]) -> [u8; 32] {
    let mut hash = tagged_hasher(REGISTRATION);
    hash.update(&role.to_le_bytes());
    hash.update(&(bytes.len() as u64).to_le_bytes());
    hash.update(bytes);
    finish(hash)
}

fn tagged_hasher(role: u8) -> Keccak {
    let mut hash = Keccak::v256();
    hash.update(PROFILE);
    hash.update(&[role]);
    hash
}

fn finish(hash: Keccak) -> [u8; 32] {
    let mut result = [0; 32];
    hash.finalize(&mut result);
    result
}

#[derive(Clone)]
pub struct Transcript {
    prefix: Vec<u8>,
}

impl fmt::Debug for Transcript {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Transcript")
            .field("prefix_len", &self.prefix.len())
            .finish_non_exhaustive()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GrindingExhausted;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ChallengeExhausted;

impl fmt::Display for ChallengeExhausted {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("terminal field challenge sampling exhausted")
    }
}

impl core::error::Error for ChallengeExhausted {}

impl Transcript {
    pub fn new(registration_digest: [u8; 32], nonce: [u8; 32], public_inputs: &[F]) -> Self {
        let mut prefix = Vec::with_capacity(72 + 8 * public_inputs.len());
        prefix.extend_from_slice(&registration_digest);
        prefix.extend_from_slice(&nonce);
        prefix.extend_from_slice(&(public_inputs.len() as u64).to_le_bytes());
        write_fields(&mut prefix, public_inputs);
        Self { prefix }
    }

    fn append_header(&mut self, tag: u32, representation: u8, count: usize) {
        self.prefix.extend_from_slice(&tag.to_le_bytes());
        self.prefix.push(representation);
        self.prefix.extend_from_slice(&(count as u64).to_le_bytes());
    }

    pub fn append(&mut self, tag: u32, bytes: &[u8]) {
        self.append_header(tag, 0, bytes.len());
        self.prefix.extend_from_slice(bytes);
    }

    pub fn append_fields(&mut self, tag: u32, fields: &[F]) {
        self.append_header(tag, 1, fields.len());
        write_fields(&mut self.prefix, fields);
    }

    fn round(&self, kind: u8) -> Keccak {
        let mut hash = tagged_hasher(kind);
        hash.update(&(self.prefix.len() as u64).to_le_bytes());
        hash.update(&self.prefix);
        hash
    }

    fn field_coordinate(mut hash: Keccak, coordinate: u8) -> Result<F, ChallengeExhausted> {
        hash.update(&[coordinate]);
        for reject in 0..8u64 {
            let mut sample = hash.clone();
            sample.update(&reject.to_le_bytes());
            let output = finish(sample);
            let word = u64::from_le_bytes(output[..8].try_into().unwrap());
            if word < F::ORDER {
                return Ok(F::from_canonical_u64(word));
            }
        }
        Err(ChallengeExhausted)
    }

    pub fn challenge_base(&self, role: u32, coord: u32) -> Result<F, ChallengeExhausted> {
        let mut hash = self.round(BASE_CHALLENGE);
        hash.update(&role.to_le_bytes());
        hash.update(&coord.to_le_bytes());
        Self::field_coordinate(hash, 0)
    }

    pub fn challenge_extension(&self, role: u32, coord: u32) -> Result<E, ChallengeExhausted> {
        self.challenge_extension_at(role, coord, 0)
    }

    pub fn challenge_extension_at(
        &self,
        role: u32,
        coord: u32,
        retry: u64,
    ) -> Result<E, ChallengeExhausted> {
        let mut hash = self.round(EXTENSION_CHALLENGE);
        hash.update(&role.to_le_bytes());
        hash.update(&coord.to_le_bytes());
        hash.update(&retry.to_le_bytes());
        Ok(E::from_basefield_array([
            Self::field_coordinate(hash.clone(), 0)?,
            Self::field_coordinate(hash, 1)?,
        ]))
    }

    fn work_limit(bits: u32) -> Option<u64> {
        128u64.checked_shl(bits).filter(|&limit| limit != 0)
    }

    fn work_prefix(&self, bits: u32) -> Keccak {
        let mut hash = self.round(WORK);
        hash.update(&bits.to_le_bytes());
        hash
    }

    fn meets_work(mut hash: Keccak, bits: u32, index: u64) -> bool {
        hash.update(&index.to_le_bytes());
        let output = finish(hash);
        u64::from_be_bytes(output[..8].try_into().unwrap()).leading_zeros() >= bits
    }

    pub fn grind(&self, bits: u32) -> Result<u64, GrindingExhausted> {
        let limit = Self::work_limit(bits).ok_or(GrindingExhausted)?;
        let prefix = self.work_prefix(bits);
        (0..limit)
            .find(|&index| Self::meets_work(prefix.clone(), bits, index))
            .ok_or(GrindingExhausted)
    }

    pub fn verify_work(&self, bits: u32, index: u64) -> bool {
        Self::work_limit(bits).is_some_and(|limit| index < limit)
            && Self::meets_work(self.work_prefix(bits), bits, index)
    }

    pub fn query_index(&self, query: u32, log_size: u32) -> usize {
        assert!(log_size < usize::BITS);
        let mut hash = self.round(QUERY);
        hash.update(&query.to_le_bytes());
        hash.update(&log_size.to_le_bytes());
        let output = finish(hash);
        let word = u64::from_le_bytes(output[..8].try_into().unwrap());
        (word as usize) & ((1usize << log_size) - 1)
    }
}
