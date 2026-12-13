use crate::local_object_ids::redb::{RedbTerm, TermHash};
use redb::Value;
use std::collections::HashMap;

/// The terms added by a transaction that are not yet committed.
///
/// The terms are stored as their encoding (see [`RedbTerm::encode_into`]) back to back in a single
/// buffer, instead of one allocation per term. This matters for large transactions: allocating
/// and freeing millions of small objects is a significant part of the cost of a commit.
#[derive(Default)]
pub(crate) struct PendingTerms {
    /// The encoded terms, back to back.
    encoded: Vec<u8>,
    /// The id of each term and the start of its encoding in `encoded`, in insertion order.
    entries: Vec<(i64, usize)>,
    /// The index in `entries` of the pending terms, by the hash of the term.
    by_hash: HashMap<TermHash, usize>,
}

impl PendingTerms {
    /// Returns the number of pending terms.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns the id and the encoding of the pending term with the given hash.
    pub fn get_by_hash(&self, hash: &TermHash) -> Option<(i64, &[u8])> {
        self.by_hash.get(hash).map(|index| self.entry(*index))
    }

    /// Returns the id and the encoding of the term at `index` in `entries`.
    fn entry(&self, index: usize) -> (i64, &[u8]) {
        let (id, start) = self.entries[index];
        let end = self
            .entries
            .get(index + 1)
            .map_or(self.encoded.len(), |(_, next)| *next);
        (id, &self.encoded[start..end])
    }

    /// Reserves capacity for `additional` terms.
    pub fn reserve(&mut self, additional: usize) {
        self.entries.reserve(additional);
        self.by_hash.reserve(additional);
    }

    /// Adds a term whose hash is already known.
    pub fn push_with_hash(&mut self, id: i64, hash: TermHash, term: &RedbTerm<'_>) {
        self.by_hash.insert(hash, self.entries.len());
        self.entries.push((id, self.encoded.len()));
        term.encode_into(&mut self.encoded);
    }

    /// Adds a term.
    pub fn push(&mut self, id: i64, term: &RedbTerm<'_>) {
        let start = self.encoded.len();
        term.encode_into(&mut self.encoded);
        let hash = TermHash::of_encoded(&self.encoded[start..]);
        self.by_hash.insert(hash, self.entries.len());
        self.entries.push((id, start));
    }

    /// Returns the pending terms with their encoding, in insertion order.
    pub fn iter(&self) -> impl Iterator<Item = (i64, &[u8])> {
        (0..self.entries.len()).map(|index| self.entry(index))
    }

    /// Returns the pending terms with their decoded representation, in insertion order.
    pub fn iter_terms(&self) -> impl Iterator<Item = (i64, RedbTerm<'_>)> {
        self.iter()
            .map(|(id, encoded)| (id, RedbTerm::from_bytes(encoded)))
    }

    /// Returns the pending terms sorted by id. If an id was added multiple times, the term that
    /// was added last wins.
    pub fn sorted_by_id(&self) -> Vec<(i64, &[u8])> {
        let mut terms = self.iter().collect::<Vec<_>>();
        // A stable sort keeps the insertion order of equal ids.
        terms.sort_by_key(|(id, _)| *id);
        let mut result: Vec<(i64, &[u8])> = Vec::with_capacity(terms.len());
        for term in terms {
            match result.last_mut() {
                Some(last) if last.0 == term.0 => *last = term,
                _ => result.push(term),
            }
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn term(value: &str) -> RedbTerm<'_> {
        RedbTerm {
            term_type: 1,
            value,
            data_type: None,
            language: Some("en"),
        }
    }

    #[test]
    fn push_and_iterate() {
        let mut pending = PendingTerms::default();
        pending.push(5, &term("a"));
        pending.push_with_hash(
            2,
            TermHash::of_term(&term("b"), &mut Vec::new()),
            &term("b"),
        );
        pending.push(5, &term("c"));

        assert_eq!(pending.len(), 3);
        assert_eq!(
            pending.iter_terms().collect::<Vec<_>>(),
            vec![(5, term("a")), (2, term("b")), (5, term("c"))]
        );
        assert_eq!(
            pending
                .get_by_hash(&TermHash::of_term(&term("b"), &mut Vec::new()))
                .map(|(id, encoded)| (id, RedbTerm::from_bytes(encoded))),
            Some((2, term("b")))
        );
        assert_eq!(
            pending.get_by_hash(&TermHash::of_term(&term("x"), &mut Vec::new())),
            None
        );

        let sorted = pending
            .sorted_by_id()
            .into_iter()
            .map(|(id, encoded)| (id, RedbTerm::from_bytes(encoded)))
            .collect::<Vec<_>>();
        assert_eq!(sorted, vec![(2, term("b")), (5, term("c"))]);
    }
}
