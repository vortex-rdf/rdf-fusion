//! The object id dictionary: vortex-rdf term codes as rdf-fusion `Int64` ids.

use crate::VortexStorageError;
use async_trait::async_trait;
use datafusion::arrow::array::{Array, ArrayRef, Int64Array};
use datafusion::common::ScalarValue;
use rdf_fusion_common::{GraphNameRef, Term, TermRef};
use rdf_fusion_encoding::object_id::{
    ObjectIdDataType, ObjectIdDictionary, ObjectIdDictionaryError,
};
use rdf_fusion_encoding::plain_term::{
    PLAIN_TERM_ENCODING, PlainTermArray, PlainTermArrayElementBuilder, PlainTermScalar,
};
use rdf_fusion_encoding::typed_family::{TypedFamilyArray, TypedFamilyEncodingRef};
use rdf_fusion_encoding::{EncodingArray, TermEncoding};
use std::collections::HashMap;
use std::fmt::{Debug, Formatter};
use std::str::FromStr;
use vortex_rdf_core::{DictReader, TermCode};

/// Maps oxrdf terms to the term codes of a vortex-rdf dictionary and back.
///
/// The default graph is not a dictionary term: its code, when the store has one,
/// comes from the dictionary's kind ranges.
#[derive(Clone)]
pub struct VortexObjectIdDictionary {
    reader: DictReader,
    default_graph: Option<TermCode>,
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
        })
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

    /// Decodes `codes` in input order; each distinct code is read once.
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
                    .cloned()
                    .ok_or(VortexStorageError::Corrupt(
                        "a distinct code has no decoded term",
                    ))
            })
            .collect()
    }

    /// The terms of the distinct `codes` (in order of first appearance), and for each of
    /// `codes` the position of its term among them.
    async fn decode_distinct(
        &self,
        codes: &[TermCode],
    ) -> Result<(Vec<Term>, Vec<usize>), VortexStorageError> {
        let mut distinct: Vec<TermCode> = Vec::new();
        let mut slot_of: HashMap<TermCode, usize> = HashMap::new();
        let slots: Vec<usize> = codes
            .iter()
            .map(|code| {
                *slot_of.entry(*code).or_insert_with(|| {
                    distinct.push(*code);
                    distinct.len() - 1
                })
            })
            .collect();

        let mut terms: Vec<Option<Term>> = vec![None; distinct.len()];
        let mut failure: Option<VortexStorageError> = None;
        self.reader
            .decode_many_with(&distinct, |i, spelling| {
                if failure.is_some() {
                    return;
                }
                match spelling {
                    None => failure = Some(VortexStorageError::UnknownCode(distinct[i])),
                    Some(spelling) => match Term::from_str(spelling) {
                        Ok(term) => terms[i] = Some(term),
                        Err(e) => {
                            failure = Some(VortexStorageError::InvalidSpelling {
                                spelling: spelling.to_owned(),
                                message: e.to_string(),
                            })
                        }
                    },
                }
            })
            .await?;
        if let Some(failure) = failure {
            return Err(failure);
        }

        let terms = terms
            .into_iter()
            .map(|term| {
                term.ok_or(VortexStorageError::Corrupt(
                    "vortex-rdf skipped a code of the decode callback",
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
                    builder.append_term(term.as_ref());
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
    use rdf_fusion_common::NamedNodeRef;
    use std::sync::Arc;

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
        for kind in FIXTURE_STORES {
            let fx = Fixture::from_nquads(
                "<http://ex/\u{e4}> <http://ex/p> \"line1\\nline2 \\\"q\\\" \\\\ \\t é 中文 😀\" .\n",
                kind,
                vec![],
            )
            .await;
            let object = Term::from(rdf_fusion_common::Literal::new_simple_literal(
                "line1\nline2 \"q\" \\ \t é 中文 😀",
            ));
            let subject = Term::from(
                rdf_fusion_common::NamedNode::new("http://ex/\u{e4}").unwrap(),
            );
            for term in [object, subject] {
                let code = fx
                    .dictionary
                    .encode_term(term.as_ref())
                    .await
                    .unwrap()
                    .unwrap();
                assert_eq!(
                    fx.dictionary.decode_terms(&[code]).await.unwrap(),
                    vec![term],
                    "{kind:?}"
                );
            }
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
            assert!(matches!(
                fx.dictionary.decode_terms(&[u32::MAX as u64]).await,
                Err(VortexStorageError::UnknownCode(_))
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
}
