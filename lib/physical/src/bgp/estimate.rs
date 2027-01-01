//! Estimates how many rows the joins of a basic graph pattern put out.

use datafusion::arrow::datatypes::Schema;
use datafusion::common::Statistics;
use std::collections::HashMap;

/// How many values the variables of a basic graph pattern take, estimated: for each variable, the
/// most distinct values that one of the patterns has for it.
///
/// The joins are estimated as if all values of a variable were equally common and the patterns
/// independent of each other. So a row that binds `?product` finds `rows / products` rows of the
/// pattern `?purchase ex:for ?product`: more than one if products are repeated there, and less than
/// one if the pattern lacks many of the products that another pattern has.
///
/// A column without a distinct count is taken to hold a different value in every row. No pattern
/// then finds more than one row, so nothing changes for storages that report no distinct counts.
#[derive(Debug, Default)]
pub(super) struct VariableValues(HashMap<String, f64>);

impl VariableValues {
    /// Takes the distinct counts of a pattern into account.
    pub(super) fn add_pattern(&mut self, pattern: &Schema, statistics: &Statistics) {
        for (field, column) in pattern.fields().iter().zip(&statistics.column_statistics)
        {
            let count = column
                .distinct_count
                .get_value()
                .or_else(|| statistics.num_rows.get_value())
                .map_or(1.0, |count| *count as f64);
            let most = self.0.entry(field.name().clone()).or_insert(1.0);
            *most = most.max(count);
        }
    }

    /// How many of the `rows` rows of `pattern` a row with the variables of `joined` finds on
    /// average.
    pub(super) fn matches_per_row(
        &self,
        joined: &Schema,
        pattern: &Schema,
        rows: f64,
    ) -> f64 {
        pattern
            .fields()
            .iter()
            .filter(|field| joined.index_of(field.name()).is_ok())
            .filter_map(|field| self.0.get(field.name()))
            .fold(rows, |rows, values| rows / values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::datatypes::{DataType, Field};
    use datafusion::common::ColumnStatistics;
    use datafusion::common::stats::Precision;

    fn schema(variables: &[&str]) -> Schema {
        let field = |name: &&str| Field::new(*name, DataType::Int64, false);
        Schema::new(variables.iter().map(field).collect::<Vec<_>>())
    }

    /// The variables of a pattern, with their distinct counts.
    type Variables<'a> = &'a [(&'a str, Option<usize>)];

    /// The values of the variables of `patterns`, which are given with their rows.
    fn values(patterns: &[(usize, Variables<'_>)]) -> VariableValues {
        let mut values = VariableValues::default();
        for (rows, variables) in patterns {
            let names = variables.iter().map(|(name, _)| *name).collect::<Vec<_>>();
            let mut statistics =
                Statistics::default().with_num_rows(Precision::Inexact(*rows));
            for (_, distinct) in *variables {
                statistics = statistics.add_column_statistics(ColumnStatistics {
                    distinct_count: distinct
                        .map_or(Precision::Absent, Precision::Inexact),
                    ..ColumnStatistics::new_unknown()
                });
            }
            values.add_pattern(&schema(&names), &statistics);
        }
        values
    }

    #[test]
    fn a_pattern_shares_its_rows_out_among_the_values_of_the_joined_variables() {
        let values = values(&[
            (2_000, &[("offer", Some(2_000)), ("product", Some(250))]),
            (1_500, &[("purchase", Some(1_500)), ("product", Some(200))]),
            (400, &[("offer", Some(400))]),
        ]);
        let matches = |joined: &[&str], pattern: &[&str], rows| {
            values.matches_per_row(&schema(joined), &schema(pattern), rows)
        };
        // 250 products are on offer: the purchases have at most as many.
        let purchases = ["purchase", "product"];
        assert_eq!(matches(&["offer", "product"], &purchases, 1_500.0), 6.0);
        // One offer in five is in the third pattern.
        assert_eq!(matches(&["offer", "product"], &["offer"], 400.0), 0.2);
        // Both variables are bound, or none.
        let offers = ["offer", "product"];
        assert_eq!(matches(&["product", "offer"], &offers, 2_000.0), 0.004);
        assert_eq!(matches(&["region"], &offers, 2_000.0), 2_000.0);
    }

    #[test]
    fn no_pattern_multiplies_the_rows_without_distinct_counts() {
        let patterns: [(usize, Variables<'_>); 2] = [
            (2_000, &[("offer", None), ("product", None)]),
            (1_500, &[("purchase", None), ("product", None)]),
        ];
        let values = values(&patterns);
        for (rows, pattern) in patterns {
            for (variable, _) in pattern {
                let names = pattern.iter().map(|(name, _)| *name).collect::<Vec<_>>();
                let matches = values.matches_per_row(
                    &schema(&[variable]),
                    &schema(&names),
                    rows as f64,
                );
                assert!(matches <= 1.0, "{names:?} by {variable}: {matches}");
            }
        }
    }
}
