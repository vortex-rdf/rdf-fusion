//! Reads from the filters of a basic graph pattern what they require of its variables.

use datafusion::logical_expr::Expr;
use rdf_fusion_common::Term;
use rdf_fusion_encoding::RdfFusionEncodings;
use rdf_fusion_extensions::functions::BuiltinName;
use rdf_fusion_extensions::storage::{ObjectComparison, ObjectCondition};
use rdf_fusion_logical::expr::{try_extract_scalar_term, unwrap_encoding_changes};

/// The variable that `filter` compares with a literal, and the condition on its values. For
/// example, `"2008-02-01"^^xsd:date > ?date` requires `?date < "2008-02-01"^^xsd:date`.
pub(super) fn object_condition<'a>(
    filter: &'a Expr,
    encodings: &RdfFusionEncodings,
) -> Option<(&'a str, ObjectCondition)> {
    use ObjectComparison::{Greater, GreaterOrEqual, Less, LessOrEqual};

    let (operator, left, right) = comparison(filter)?;
    // The operator if the variable is on the left, or on the right.
    let (operator, mirrored) = match operator {
        BuiltinName::LessThan => (Less, Greater),
        BuiltinName::LessOrEqual => (LessOrEqual, GreaterOrEqual),
        BuiltinName::GreaterThan => (Greater, Less),
        BuiltinName::GreaterOrEqual => (GreaterOrEqual, LessOrEqual),
        _ => return None,
    };
    let (variable, operator, value) = match (variable(left), variable(right)) {
        (Some(variable), None) => (variable, operator, right),
        (None, Some(variable)) => (variable, mirrored, left),
        _ => return None,
    };
    match try_extract_scalar_term(encodings, value)? {
        Term::Literal(literal) => {
            Some((variable, ObjectCondition::Compare(operator, literal)))
        }
        _ => None,
    }
}

/// The two variables that `filter` requires to be equal, as in `?a = ?b`.
pub(super) fn equal_variables(filter: &Expr) -> Option<(&str, &str)> {
    match comparison(filter)? {
        (BuiltinName::Equal, left, right) => Some((variable(left)?, variable(right)?))
            .filter(|(left, right)| left != right),
        _ => None,
    }
}

/// The function and the operands of `filter`, if it is a call of a function with two arguments,
/// such as a SPARQL comparison.
fn comparison(filter: &Expr) -> Option<(BuiltinName, &Expr, &Expr)> {
    match call(filter)? {
        (BuiltinName::EffectiveBooleanValue, [condition]) => match call(condition)? {
            (operator, [left, right]) => Some((operator, left, right)),
            _ => None,
        },
        _ => None,
    }
}

/// The function and the arguments of `expr`, if it is a call of a SPARQL function.
fn call(expr: &Expr) -> Option<(BuiltinName, &[Expr])> {
    match expr {
        Expr::ScalarFunction(call) => {
            Some((BuiltinName::try_from(call.func.name()).ok()?, &call.args))
        }
        _ => None,
    }
}

/// The name of the variable that `expr` is, in any encoding.
fn variable(expr: &Expr) -> Option<&str> {
    match unwrap_encoding_changes(expr) {
        Expr::Column(column) => Some(&column.name),
        _ => None,
    }
}
