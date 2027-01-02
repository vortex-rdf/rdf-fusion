//! The object id dictionary: vortex-rdf term codes as rdf-fusion `Int64` ids.

use crate::VortexStorageError;
use async_trait::async_trait;
use datafusion::arrow::array::{Array, ArrayRef, Int64Array};
use datafusion::common::ScalarValue;
use foldhash::{HashMap, HashMapExt};
use rdf_fusion_common::{GraphNameRef, Term, TermRef};
use rdf_fusion_encoding::object_id::{
    ObjectIdDataType, ObjectIdDictionary, ObjectIdDictionaryError,
};
use rdf_fusion_encoding::plain_term::{
    PLAIN_TERM_ENCODING, PlainTermArray, PlainTermArrayElementBuilder, PlainTermScalar,
};
use rdf_fusion_encoding::typed_family::{TypedFamilyArray, TypedFamilyEncodingRef};
use rdf_fusion_encoding::{EncodingArray, TermEncoding};
use std::fmt::{Debug, Formatter};
use std::sync::{Arc, RwLock};
use vortex_rdf_core::{DictReader, Keep, TermCode, TermPredicate};

/// Maximum number of decoded terms held in the cross-query cache before it is cleared.
const DECODE_CACHE_CAP: usize = 1_000_000;

/// Maps oxrdf terms to the term codes of a vortex-rdf dictionary and back.
///
/// The default graph is not a dictionary term: its code, when the store has one,
/// comes from the dictionary's kind ranges. Decoded terms are cached across queries
/// in an `Arc<Term>` map shared by all clones of the dictionary (cleared when it
/// exceeds 1,000,000 entries).
#[derive(Clone)]
pub struct VortexObjectIdDictionary {
    reader: DictReader,
    default_graph: Option<TermCode>,
    cache: Arc<RwLock<HashMap<TermCode, Arc<Term>>>>,
    cache_cap: usize,
}

impl Debug for VortexObjectIdDictionary {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VortexObjectIdDictionary")
            .field("dictionary_id", &self.reader.dictionary_id())
            .field("len", &self.reader.len())
            .finish()
    }
}

impl VortexObjectIdDictionary {
    pub async fn new(reader: DictReader) -> Result<Self, VortexStorageError> {
        let default_graph = reader.kind_ranges().await?.default_graph;
        Ok(Self {
            reader,
            default_graph,
            cache: Arc::new(RwLock::new(HashMap::new())),
            cache_cap: DECODE_CACHE_CAP,
        })
    }

    #[cfg(test)]
    fn with_cache_cap(mut self, cap: usize) -> Self {
        self.cache = Arc::new(RwLock::new(HashMap::new()));
        self.cache_cap = cap;
        self
    }

    #[cfg(test)]
    fn cache_len(&self) -> usize {
        self.cache.read().expect("decode cache lock poisoned").len()
    }

    /// The code of the default graph, if the store has quads in it.
    pub fn default_graph_code(&self) -> Option<TermCode> {
        self.default_graph
    }

    pub fn dictionary_id(&self) -> u64 {
        self.reader.dictionary_id()
    }

    /// The code of `term`, or `None` when the dictionary does not hold it.
    pub async fn encode_term(
        &self,
        term: TermRef<'_>,
    ) -> Result<Option<TermCode>, VortexStorageError> {
        Ok(self.reader.encode(&term.to_string()).await?)
    }

    /// The code of `graph`, or `None` when the dictionary does not hold it.
    pub async fn encode_graph(
        &self,
        graph: GraphNameRef<'_>,
    ) -> Result<Option<TermCode>, VortexStorageError> {
        match graph {
            GraphNameRef::DefaultGraph => Ok(self.default_graph),
            GraphNameRef::NamedNode(node) => self.encode_term(node.into()).await,
            GraphNameRef::BlankNode(node) => self.encode_term(node.into()).await,
        }
    }

    /// The keep of the terms that pass `predicate` by the dictionary's order, and of those that
    /// only their text or value decides.
    pub(crate) async fn keep_passing(
        &self,
        predicate: &TermPredicate,
    ) -> Result<Keep, VortexStorageError> {
        let ranges = self.reader.filter_ranges(predicate).await?;
        Ok(Keep::ranges(
            ranges.passed.into_iter().chain(ranges.undecided),
        ))
    }

    /// Decodes `codes` in input order; each distinct code is read at most once and cached.
    pub async fn decode_terms(
        &self,
        codes: &[TermCode],
    ) -> Result<Vec<Term>, VortexStorageError> {
        let (distinct, slots) = self.decode_distinct(codes).await?;
        slots
            .into_iter()
            .map(|slot| {
                distinct
                    .get(slot)
                    .map(|term| Term::clone(term.as_ref()))
                    .ok_or(VortexStorageError::Corrupt(
                        "a distinct code has no decoded term",
                    ))
            })
            .collect()
    }

    /// The terms of the distinct `codes` (in order of first appearance), and for each of
    /// `codes` the position of its term among them.
    ///
    /// Cache hits clone only the [`Arc`]; only distinct misses are decoded from `reader` and
    /// inserted into the shared cache.
    async fn decode_distinct(
        &self,
        codes: &[TermCode],
    ) -> Result<(Vec<Arc<Term>>, Vec<usize>), VortexStorageError> {
        let mut distinct: Vec<TermCode> = Vec::new();
        let mut slot_of: HashMap<TermCode, usize> = HashMap::with_capacity(codes.len());
        let slots: Vec<usize> = codes
            .iter()
            .map(|code| {
                *slot_of.entry(*code).or_insert_with(|| {
                    distinct.push(*code);
                    distinct.len() - 1
                })
            })
            .collect();

        let mut terms: Vec<Option<Arc<Term>>> = vec![None; distinct.len()];
        let mut miss_slots: Vec<usize> = Vec::new();
        let mut miss_codes: Vec<TermCode> = Vec::new();
        {
            let cache = self.cache.read().expect("decode cache lock poisoned");
            for (i, &code) in distinct.iter().enumerate() {
                if let Some(term) = cache.get(&code) {
                    terms[i] = Some(Arc::clone(term));
                } else {
                    miss_slots.push(i);
                    miss_codes.push(code);
                }
            }
        }

        if !miss_codes.is_empty() {
            // Every position is visited, with `None` only for a code past the
            // dictionary's end.
            let mut decoded: Vec<Option<Arc<Term>>> = vec![None; miss_codes.len()];
            self.reader
                .decode_terms_with(&miss_codes, |i, term| decoded[i] = term.map(Arc::new))
                .await?;
            let decoded: Vec<Arc<Term>> = decoded
                .into_iter()
                .zip(&miss_codes)
                .map(|(term, &code)| term.ok_or(VortexStorageError::UnknownCode(code)))
                .collect::<Result<Vec<_>, _>>()?;

            for (&slot, term) in miss_slots.iter().zip(&decoded) {
                terms[slot] = Some(Arc::clone(term));
            }

            if self.cache_cap > 0 {
                let mut cache = self.cache.write().expect("decode cache lock poisoned");
                if cache.len().saturating_add(decoded.len()) > self.cache_cap {
                    cache.clear();
                }
                if decoded.len() <= self.cache_cap {
                    for (&code, term) in miss_codes.iter().zip(decoded) {
                        cache.insert(code, term);
                    }
                }
            }
        }

        let terms = terms
            .into_iter()
            .map(|term| {
                term.ok_or(VortexStorageError::Corrupt(
                    "a distinct code has no decoded term",
                ))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok((terms, slots))
    }
}

fn int64_ids(array: &ArrayRef) -> Result<&Int64Array, ObjectIdDictionaryError> {
    array.as_any().downcast_ref::<Int64Array>().ok_or_else(|| {
        ObjectIdDictionaryError::UnexpectedObjectIdFormat(format!(
            "Expected Int64Array, got {:?}",
            array.data_type()
        ))
    })
}

#[async_trait]
impl ObjectIdDictionary for VortexObjectIdDictionary {
    fn object_id_data_type(&self) -> ObjectIdDataType {
        ObjectIdDataType::Int64
    }

    async fn try_get_object_id(
        &self,
        term: &PlainTermScalar,
    ) -> Result<Option<ScalarValue>, ObjectIdDictionaryError> {
        let Ok(term) = term.as_term() else {
            return Ok(None);
        };
        let code = self.encode_term(term).await?;
        Ok(code.map(|code| ScalarValue::Int64(Some(code as i64))))
    }

    async fn decode_array(
        &self,
        array: &ArrayRef,
    ) -> Result<PlainTermArray, ObjectIdDictionaryError> {
        let ids = int64_ids(array)?;
        let codes: Vec<TermCode> =
            ids.iter().flatten().map(|id| id as TermCode).collect();
        let (distinct, slots) = self.decode_distinct(&codes).await?;

        let mut slots = slots.into_iter();
        let mut builder = PlainTermArrayElementBuilder::with_capacity(ids.len());
        for id in ids.iter() {
            match id {
                None => builder.append_null(),
                Some(_) => {
                    let term = slots.next().and_then(|slot| distinct.get(slot)).ok_or(
                        VortexStorageError::Corrupt("a non-null id has no decoded term"),
                    )?;
                    builder.append_term(term.as_ref().as_ref());
                }
            }
        }
        Ok(builder.finish())
    }

    async fn decode_array_to_typed_family(
        &self,
        encoding: &TypedFamilyEncodingRef,
        array: &ArrayRef,
    ) -> Result<TypedFamilyArray, ObjectIdDictionaryError> {
        let plain = self.decode_array(array).await?;
        let plain_terms = PLAIN_TERM_ENCODING
            .try_new_array(plain.into_array_ref())
            .expect("Decoded Plain Term Array");
        Ok(encoding.cast_from_plain_term_array(&plain_terms)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{FIXTURE_STORES, Fixture};
    use rdf_fusion_common::{Literal, NamedNode, NamedNodeRef};
    use std::str::FromStr;

    #[tokio::test]
    async fn round_trips_every_term_kind() {
        for kind in FIXTURE_STORES {
            let fx = Fixture::new(kind).await;
            for s in [
                "<http://ex/a>",
                "_:b1",
                "\"01\"^^<http://www.w3.org/2001/XMLSchema#integer>",
                "\"x\"@en",
            ] {
                let term = Term::from_str(s).unwrap();
                let code = fx
                    .dictionary
                    .encode_term(term.as_ref())
                    .await
                    .unwrap()
                    .unwrap();
                assert_eq!(
                    fx.dictionary.decode_terms(&[code]).await.unwrap(),
                    vec![term],
                    "{kind:?} {s}"
                );
            }
        }
    }

    #[tokio::test]
    async fn decodes_escapes_and_non_ascii() {
        // Objects, each beside the term it names, decoded from the spellings
        // the store keeps for them: escapes (`\b` and `\f` kept by name, other
        // control characters as `\u` escapes), a `^^<` inside a value, the
        // empty literal and a non-ASCII IRI. The upper-case language tag, the
        // `xsd:string` typing and the `\U` escape are rewritten before they are
        // stored (lower case, a simple literal, the character itself).
        let integer = NamedNode::new("http://www.w3.org/2001/XMLSchema#integer").unwrap();
        let objects = [
            (
                "\"line1\\nline2 \\\"q\\\" \\\\ \\t é 中文 😀\"",
                Term::from(Literal::new_simple_literal(
                    "line1\nline2 \"q\" \\ \t é 中文 😀",
                )),
            ),
            (
                "\"cr\\r \\u0001 \\b \\f \\u007F \\U0001F600\"",
                Term::from(Literal::new_simple_literal(
                    "cr\r \u{1} \u{8} \u{c} \u{7f} 😀",
                )),
            ),
            (
                "\"tricky \\\"^^<not-a-dt>\"",
                Term::from(Literal::new_simple_literal("tricky \"^^<not-a-dt>")),
            ),
            (
                "\"hello\"@en-US",
                Term::from(
                    Literal::new_language_tagged_literal("hello", "en-us").unwrap(),
                ),
            ),
            (
                "\"42\"^^<http://www.w3.org/2001/XMLSchema#integer>",
                Term::from(Literal::new_typed_literal("42", integer)),
            ),
            (
                "\"abc\"^^<http://www.w3.org/2001/XMLSchema#string>",
                Term::from(Literal::new_simple_literal("abc")),
            ),
            ("\"\"", Term::from(Literal::new_simple_literal(""))),
            (
                "<http://ex/\u{e4}/中文>",
                Term::from(NamedNode::new("http://ex/\u{e4}/中文").unwrap()),
            ),
        ];
        let nquads: String = objects
            .iter()
            .map(|(object, _)| format!("<http://ex/\u{e4}> <http://ex/p> {object} .\n"))
            .collect();
        let subject = Term::from(NamedNode::new("http://ex/\u{e4}").unwrap());
        let terms: Vec<Term> = objects
            .into_iter()
            .map(|(_, term)| term)
            .chain([subject])
            .collect();
        for kind in FIXTURE_STORES {
            let fx = Fixture::from_nquads(&nquads, kind, vec![]).await;
            let mut codes = Vec::new();
            for term in &terms {
                let code = fx.dictionary.encode_term(term.as_ref()).await.unwrap();
                codes.push(code.unwrap_or_else(|| panic!("{kind:?}: {term} is stored")));
            }
            assert_eq!(
                fx.dictionary.decode_terms(&codes).await.unwrap(),
                terms,
                "{kind:?}"
            );
        }
    }

    #[tokio::test]
    async fn decode_array_keeps_nulls_and_repeats() {
        for kind in FIXTURE_STORES {
            let fx = Fixture::new(kind).await;
            let a = fx.code("<http://ex/a>").await;
            let b1 = fx.code("_:b1").await;
            let ids: ArrayRef = Arc::new(Int64Array::from(vec![
                Some(a as i64),
                None,
                Some(a as i64),
                Some(b1 as i64),
            ]));
            let plain = fx.dictionary.decode_array(&ids).await.unwrap();
            let term = |i: usize| {
                plain
                    .try_as_scalar(i)
                    .unwrap()
                    .as_term()
                    .map(|t| t.into_owned())
            };
            let a_term = Term::from_str("<http://ex/a>").unwrap();
            assert_eq!(term(0).unwrap(), a_term, "{kind:?}");
            assert!(term(1).is_err(), "{kind:?}");
            assert_eq!(term(2).unwrap(), a_term, "{kind:?}");
            assert_eq!(
                term(3).unwrap(),
                Term::from_str("_:b1").unwrap(),
                "{kind:?}"
            );
        }
    }

    #[tokio::test]
    async fn unknown_terms_and_codes() {
        for kind in FIXTURE_STORES {
            let fx = Fixture::new(kind).await;
            let nope =
                PlainTermScalar::from(NamedNodeRef::new("http://ex/nope").unwrap());
            assert_eq!(fx.dictionary.try_get_object_id(&nope).await.unwrap(), None);
            // Beside a stored term's code, the error names the missing one.
            let known = fx
                .dictionary
                .encode_term(NamedNodeRef::new("http://ex/a").unwrap().into())
                .await
                .unwrap()
                .unwrap();
            let missing = u64::from(u32::MAX);
            assert!(matches!(
                fx.dictionary.decode_terms(&[known, missing]).await,
                Err(VortexStorageError::UnknownCode(code)) if code == missing
            ));
        }
    }

    #[tokio::test]
    async fn default_graph_code_comes_from_kind_ranges() {
        for kind in FIXTURE_STORES {
            assert_eq!(
                Fixture::new(kind).await.dictionary.default_graph_code(),
                Some(0)
            );
            let named_only = Fixture::from_nquads(
                "<http://ex/a> <http://ex/p> <http://ex/b> <http://ex/g1> .\n",
                kind,
                vec![],
            )
            .await;
            assert_eq!(named_only.dictionary.default_graph_code(), None);
        }
    }

    #[tokio::test]
    async fn decode_cache_shares_arc_across_clones_and_clears_when_full() {
        let fx = Fixture::new(FIXTURE_STORES[0]).await;
        let a = fx.code("<http://ex/a>").await;
        let b = fx.code("_:b1").await;
        let p = fx.code("<http://ex/p>").await;

        let dict = fx.dictionary.as_ref().clone().with_cache_cap(2);
        let peer = dict.clone();

        let (first, _) = dict.decode_distinct(&[a, b]).await.unwrap();
        assert_eq!(dict.cache_len(), 2);

        // Cache hit through a cloned handle returns the exact same Arc allocations.
        let (second, _) = peer.decode_distinct(&[b, a]).await.unwrap();
        assert!(Arc::ptr_eq(&first[0], &second[1]));
        assert!(Arc::ptr_eq(&first[1], &second[0]));

        // Exceeding the 2-entry cap clears the cache and inserts the new miss.
        let (third, _) = dict.decode_distinct(&[p]).await.unwrap();
        assert_eq!(third[0].as_ref(), &Term::from_str("<http://ex/p>").unwrap());
        assert_eq!(dict.cache_len(), 1);
    }
}
