//! Conditions on the objects of a pattern as predicates of vortex-rdf, which ranks the terms of its
//! dictionary by type and value, so that the objects that can meet a condition are ranges of codes.

use rdf_fusion_common::vocab::xsd;
use rdf_fusion_extensions::storage::{ObjectComparison, ObjectCondition};
use vortex_rdf_core::TermPredicate;

/// The predicate that the terms meeting `condition` pass, or `None` if vortex-rdf has none for it.
pub(crate) fn term_predicate(condition: &ObjectCondition) -> Option<TermPredicate> {
    let (comparison, literal) = match condition {
        ObjectCondition::IsLiteral => return Some(TermPredicate::IsLiteral),
        ObjectCondition::Compare(comparison, literal) => (comparison, literal),
    };
    let values = match literal.datatype() {
        xsd::DATE => "date",
        xsd::DATE_TIME => "datetime",
        _ => "num",
    };
    let operator = match comparison {
        ObjectComparison::Less => "lt",
        ObjectComparison::LessOrEqual => "le",
        ObjectComparison::Greater => "gt",
        ObjectComparison::GreaterOrEqual => "ge",
    };
    // Refuses the literals that are no number, date or dateTime.
    TermPredicate::parse(&format!("{values}_{operator}"), &literal.to_string()).ok()
}
