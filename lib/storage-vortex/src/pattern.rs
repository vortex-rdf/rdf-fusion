//! Resolving a quad pattern into the arguments of vortex-rdf's `match_pattern`.

use crate::{VortexObjectIdDictionary, VortexStorageError};
use rdf_fusion_common::{
    ActiveGraph, BlankNodeMatchingMode, GraphName, NamedNode, NamedNodePattern,
    NamedOrBlankNode, QuadComponent, QuadPattern, Term, TermPattern, Variable,
    blank_node_column_name,
};
use std::collections::HashMap;
use vortex_rdf_core::{Keep, QuadColumn, TermCode};

/// An output column of a scan and the variable name it is bound to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct OutputColumn {
    pub column: QuadColumn,
    pub name: String,
}

/// The arguments of `match_pattern` for a pattern, with the output columns and the checks
/// the match cannot express.
#[derive(Clone, Debug)]
pub(crate) struct ResolvedPattern {
    pub subject: Option<NamedOrBlankNode>,
    pub predicate: Option<NamedNode>,
    pub object: Option<Term>,
    pub graph: Option<GraphName>,
    pub graph_keep: Option<Keep>,
    /// The code of the default graph, which is NULL in the graph column. `None` when no matched
    /// row can lie in the default graph (e.g., `GRAPH ?g`), so the graph ids get no null mask.
    pub default_graph: Option<TermCode>,
    pub outputs: Vec<OutputColumn>,
    pub equalities: Vec<(QuadColumn, QuadColumn)>,
}

impl ResolvedPattern {
    /// Output columns first, then equality columns not yet listed; `[QuadColumn::S]` when both
    /// are empty.
    pub fn read_columns(&self) -> Vec<QuadColumn> {
        let mut columns: Vec<QuadColumn> = Vec::new();
        let candidates = self.outputs.iter().map(|o| o.column).chain(
            self.equalities
                .iter()
                .flat_map(|(left, right)| [*left, *right]),
        );
        for column in candidates {
            if !columns.contains(&column) {
                columns.push(column);
            }
        }
        if columns.is_empty() {
            columns.push(QuadColumn::S);
        }
        columns
    }
}

fn column_of(component: QuadComponent) -> QuadColumn {
    match component {
        QuadComponent::GraphName => QuadColumn::G,
        QuadComponent::Subject => QuadColumn::S,
        QuadComponent::Predicate => QuadColumn::P,
        QuadComponent::Object => QuadColumn::O,
    }
}

/// The constant term of `pattern`, or `None` if it matches any term.
fn constant(pattern: &TermPattern, mode: BlankNodeMatchingMode) -> Option<Term> {
    match pattern {
        TermPattern::NamedNode(node) => Some(node.clone().into()),
        TermPattern::Literal(literal) => Some(literal.clone().into()),
        TermPattern::BlankNode(node) if mode == BlankNodeMatchingMode::Filter => {
            Some(node.clone().into())
        }
        TermPattern::BlankNode(_) | TermPattern::Variable(_) => None,
    }
}

/// The name each position binds, in the order graph, subject, predicate, object. A name is
/// spelled as its column in `QuadPattern::compute_projected_components`.
fn bound_names(pattern: &QuadPattern) -> [Option<String>; 4] {
    let mode = pattern.blank_node_mode;
    let name = |p: &TermPattern| match p {
        TermPattern::Variable(variable) => Some(variable.as_str().to_owned()),
        TermPattern::BlankNode(node) if mode == BlankNodeMatchingMode::Variable => {
            Some(blank_node_column_name(node.as_ref()))
        }
        _ => None,
    };
    let variable = |v: &Variable| Some(v.as_str().to_owned());
    [
        pattern.graph_variable.as_ref().and_then(variable),
        name(&pattern.triple_pattern.subject),
        match &pattern.triple_pattern.predicate {
            NamedNodePattern::Variable(v) => variable(v),
            NamedNodePattern::NamedNode(_) => None,
        },
        name(&pattern.triple_pattern.object),
    ]
}

/// Resolves `pattern` for a store behind `dictionary`; `None` when it cannot match any quad.
///
/// `projection` indexes the outputs of `QuadPattern::compute_projected_components`.
pub(crate) async fn resolve_pattern(
    pattern: &QuadPattern,
    projection: Option<&[usize]>,
    dictionary: &VortexObjectIdDictionary,
) -> Result<Option<ResolvedPattern>, VortexStorageError> {
    let mode = pattern.blank_node_mode;
    let subject = match constant(&pattern.triple_pattern.subject, mode) {
        None => None,
        Some(Term::NamedNode(node)) => Some(node.into()),
        Some(Term::BlankNode(node)) => Some(node.into()),
        Some(Term::Literal(_)) => return Ok(None),
    };
    let predicate = match &pattern.triple_pattern.predicate {
        NamedNodePattern::NamedNode(node) => Some(node.clone()),
        NamedNodePattern::Variable(_) => None,
    };
    let object = constant(&pattern.triple_pattern.object, mode);

    // The graph the match binds, the keep of the graphs it cannot bind, and the default graph's
    // code where a matched row can lie in the default graph.
    let default = dictionary.default_graph_code();
    let (graph, graph_keep, default_graph) = match &pattern.active_graph {
        ActiveGraph::DefaultGraph => (Some(GraphName::DefaultGraph), None, default),
        ActiveGraph::Union(graphs) => match graphs.as_slice() {
            [] => return Ok(None),
            [single] => {
                if dictionary.encode_graph(single.as_ref()).await?.is_none() {
                    return Ok(None);
                }
                let default_graph = default.filter(|_| single.is_default_graph());
                (Some(single.clone()), None, default_graph)
            }
            several => {
                let mut codes: Vec<TermCode> = Vec::new();
                for member in several {
                    if let Some(code) = dictionary.encode_graph(member.as_ref()).await? {
                        codes.push(code);
                    }
                }
                if codes.is_empty() {
                    return Ok(None);
                }
                let default_graph = default.filter(|code| codes.contains(code));
                (None, Some(Keep::set(codes)), default_graph)
            }
        },
        ActiveGraph::AnyNamedGraph => {
            // The default graph's spelling is the empty string, which sorts before every other
            // term, so its code is the smallest: all named graphs lie above it.
            let keep = default.map(|default| {
                debug_assert_eq!(default, 0, "the default graph has the first code");
                Keep::range(default + 1..TermCode::MAX)
            });
            (None, keep, None)
        }
        ActiveGraph::AllGraphs => (None, None, default),
    };

    let mut outputs: Vec<OutputColumn> = pattern
        .compute_projected_components()
        .into_iter()
        .map(|(component, name)| OutputColumn {
            column: column_of(component),
            name,
        })
        .collect();
    if let Some(projection) = projection {
        outputs = projection.iter().map(|&i| outputs[i].clone()).collect();
    }

    let columns = [QuadColumn::G, QuadColumn::S, QuadColumn::P, QuadColumn::O];
    let mut first: HashMap<String, QuadColumn> = HashMap::new();
    let mut equalities = Vec::new();
    for (column, name) in columns.into_iter().zip(bound_names(pattern)) {
        let Some(name) = name else { continue };
        match first.get(&name) {
            Some(&earlier) => equalities.push((earlier, column)),
            None => {
                first.insert(name, column);
            }
        }
    }

    Ok(Some(ResolvedPattern {
        subject,
        predicate,
        object,
        graph,
        graph_keep,
        default_graph,
        outputs,
        equalities,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{Fixture, FixtureStore, quad_pattern};
    use std::str::FromStr;

    async fn resolve(
        fixture: &Fixture,
        active_graph: ActiveGraph,
        graph_variable: Option<&str>,
        spo: [&str; 3],
        mode: BlankNodeMatchingMode,
        projection: Option<&[usize]>,
    ) -> Option<ResolvedPattern> {
        let pattern =
            quad_pattern(active_graph, graph_variable, spo[0], spo[1], spo[2], mode);
        resolve_pattern(&pattern, projection, &fixture.dictionary)
            .await
            .expect("resolves")
    }

    fn resolved(resolution: Option<ResolvedPattern>) -> ResolvedPattern {
        resolution.expect("expected a resolved pattern")
    }

    fn out(column: QuadColumn, name: &str) -> OutputColumn {
        OutputColumn {
            column,
            name: name.to_owned(),
        }
    }

    fn graph(iri: &str) -> GraphName {
        GraphName::NamedNode(NamedNode::new_unchecked(iri))
    }

    #[tokio::test]
    async fn constants_fill_the_match_slots() {
        let fixture = Fixture::new(FixtureStore::Resident).await;
        let r = resolved(
            resolve(
                &fixture,
                ActiveGraph::DefaultGraph,
                None,
                ["<http://ex/a>", "<http://ex/p>", "?o"],
                BlankNodeMatchingMode::Variable,
                None,
            )
            .await,
        );
        assert_eq!(
            r.subject,
            Some(NamedOrBlankNode::from(NamedNode::new_unchecked(
                "http://ex/a"
            )))
        );
        assert_eq!(r.predicate, Some(NamedNode::new_unchecked("http://ex/p")));
        assert_eq!(r.object, None);
        assert_eq!(r.graph, Some(GraphName::DefaultGraph));
        assert_eq!(r.outputs, vec![out(QuadColumn::O, "o")]);
        assert!(r.equalities.is_empty());
        assert_eq!(r.graph_keep, None);
        // The default graph's rows have NULL graph ids.
        assert_eq!(r.default_graph, fixture.dictionary.default_graph_code());
    }

    #[tokio::test]
    async fn literal_subjects_cannot_match() {
        let fixture = Fixture::new(FixtureStore::Resident).await;
        let resolution = resolve(
            &fixture,
            ActiveGraph::DefaultGraph,
            None,
            ["\"x\"", "?p", "?o"],
            BlankNodeMatchingMode::Variable,
            None,
        )
        .await;
        assert!(resolution.is_none());
    }

    #[tokio::test]
    async fn blank_nodes_are_constants_only_in_filter_mode() {
        let fixture = Fixture::new(FixtureStore::Resident).await;
        let spo = ["_:b1", "<http://ex/p>", "?o"];
        let filter = resolved(
            resolve(
                &fixture,
                ActiveGraph::DefaultGraph,
                None,
                spo,
                BlankNodeMatchingMode::Filter,
                None,
            )
            .await,
        );
        assert_eq!(
            filter.subject,
            Some(NamedOrBlankNode::from(
                rdf_fusion_common::BlankNode::from_str("_:b1").unwrap()
            ))
        );
        assert_eq!(filter.outputs, vec![out(QuadColumn::O, "o")]);

        let variable = resolved(
            resolve(
                &fixture,
                ActiveGraph::DefaultGraph,
                None,
                spo,
                BlankNodeMatchingMode::Variable,
                None,
            )
            .await,
        );
        assert_eq!(variable.subject, None);
        assert_eq!(
            variable.outputs,
            vec![out(QuadColumn::S, "_:b1"), out(QuadColumn::O, "o")]
        );
    }

    #[tokio::test]
    async fn repeated_variables_become_equalities() {
        let fixture = Fixture::new(FixtureStore::Resident).await;
        let r = resolved(
            resolve(
                &fixture,
                ActiveGraph::DefaultGraph,
                None,
                ["?x", "<http://ex/q>", "?x"],
                BlankNodeMatchingMode::Variable,
                None,
            )
            .await,
        );
        assert_eq!(r.outputs, vec![out(QuadColumn::S, "x")]);
        assert_eq!(r.equalities, vec![(QuadColumn::S, QuadColumn::O)]);

        let r = resolved(
            resolve(
                &fixture,
                ActiveGraph::AnyNamedGraph,
                Some("g"),
                ["?g", "?p", "?o"],
                BlankNodeMatchingMode::Variable,
                None,
            )
            .await,
        );
        assert_eq!(r.equalities, vec![(QuadColumn::G, QuadColumn::S)]);
    }

    #[tokio::test]
    async fn blank_nodes_do_not_clash_with_variables() {
        let fixture = Fixture::new(FixtureStore::Resident).await;
        let r = resolved(
            resolve(
                &fixture,
                ActiveGraph::DefaultGraph,
                None,
                ["?x", "<http://ex/q>", "_:x"],
                BlankNodeMatchingMode::Variable,
                None,
            )
            .await,
        );
        assert_eq!(
            r.outputs,
            vec![out(QuadColumn::S, "x"), out(QuadColumn::O, "_:x")]
        );
        assert!(r.equalities.is_empty());

        let r = resolved(
            resolve(
                &fixture,
                ActiveGraph::DefaultGraph,
                None,
                ["_:x", "<http://ex/q>", "_:x"],
                BlankNodeMatchingMode::Variable,
                None,
            )
            .await,
        );
        assert_eq!(r.outputs, vec![out(QuadColumn::S, "_:x")]);
        assert_eq!(r.equalities, vec![(QuadColumn::S, QuadColumn::O)]);
    }

    #[tokio::test]
    async fn active_graphs_use_the_slot_or_a_keep() {
        let fixture = Fixture::new(FixtureStore::Resident).await;
        let spo = ["?s", "?p", "?o"];
        let mode = BlankNodeMatchingMode::Variable;
        let g1 = graph("http://ex/g1");
        let g2 = graph("http://ex/g2");
        // The code that is NULL in the graph column: the default graph's, where it can match.
        let default = fixture
            .dictionary
            .default_graph_code()
            .expect("the fixture has default-graph quads");

        let r = resolved(
            resolve(
                &fixture,
                ActiveGraph::Union(vec![g1.clone()]),
                None,
                spo,
                mode,
                None,
            )
            .await,
        );
        assert_eq!(r.graph, Some(g1.clone()));
        assert_eq!(r.graph_keep, None);
        assert_eq!(r.default_graph, None);

        let r = resolved(
            resolve(
                &fixture,
                ActiveGraph::Union(vec![g1.clone(), g2]),
                None,
                spo,
                mode,
                None,
            )
            .await,
        );
        assert_eq!(r.graph, None);
        let codes = [
            fixture.code("<http://ex/g1>").await,
            fixture.code("<http://ex/g2>").await,
        ];
        assert_eq!(r.graph_keep, Some(Keep::set(codes)));
        assert_eq!(r.default_graph, None);

        let r = resolved(
            resolve(
                &fixture,
                ActiveGraph::Union(vec![GraphName::DefaultGraph, g1]),
                None,
                spo,
                mode,
                None,
            )
            .await,
        );
        assert_eq!(r.graph_keep, Some(Keep::set([default, codes[0]])));
        assert_eq!(r.default_graph, Some(default));

        for unknown in [
            ActiveGraph::Union(vec![graph("http://ex/nope")]),
            ActiveGraph::Union(vec![]),
        ] {
            let resolution = resolve(&fixture, unknown, None, spo, mode, None).await;
            assert!(resolution.is_none());
        }

        let r = resolved(
            resolve(&fixture, ActiveGraph::AnyNamedGraph, None, spo, mode, None).await,
        );
        assert_eq!(r.graph_keep, Some(Keep::Range(1, TermCode::MAX)));
        assert_eq!(r.default_graph, None);

        let r = resolved(
            resolve(&fixture, ActiveGraph::AllGraphs, None, spo, mode, None).await,
        );
        assert_eq!(r.graph, None);
        assert_eq!(r.graph_keep, None);
        assert_eq!(r.default_graph, Some(default));
    }

    #[tokio::test]
    async fn projection_narrows_and_orders_outputs() {
        let fixture = Fixture::new(FixtureStore::Resident).await;
        let r = resolved(
            resolve(
                &fixture,
                ActiveGraph::DefaultGraph,
                None,
                ["?s", "?p", "?o"],
                BlankNodeMatchingMode::Variable,
                Some(&[2, 0]),
            )
            .await,
        );
        assert_eq!(
            r.outputs,
            vec![out(QuadColumn::O, "o"), out(QuadColumn::S, "s")]
        );
    }
}
