use rdf_fusion_common::Literal;
use std::fmt::{Display, Formatter};

/// A condition on the objects of a quad pattern, which a filter of the query requires (see
/// [`QuadStorageSnapshot::narrow_scan`](super::QuadStorageSnapshot::narrow_scan)).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ObjectCondition {
    /// The object is a literal.
    IsLiteral,
    /// The object compares with the literal as in a SPARQL filter, e.g.
    /// `?object < "2008-02-01"^^xsd:date`.
    Compare(ObjectComparison, Literal),
}

/// The operator of an [`ObjectCondition::Compare`], whose left operand is the object.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectComparison {
    Less,
    LessOrEqual,
    Greater,
    GreaterOrEqual,
}

impl Display for ObjectCondition {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::IsLiteral => write!(f, "isLiteral"),
            Self::Compare(comparison, literal) => write!(f, "{comparison} {literal}"),
        }
    }
}

impl Display for ObjectComparison {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}",
            match self {
                Self::Less => "<",
                Self::LessOrEqual => "<=",
                Self::Greater => ">",
                Self::GreaterOrEqual => ">=",
            }
        )
    }
}
