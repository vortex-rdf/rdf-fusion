use assert_cmd::Command;
use assert_cmd::assert::Assert;
use oxrdfio::{RdfFormat, RdfParser};
use std::str;
use tempfile::TempDir;
use vortex_rdf_core::{
    IndexType, LayoutStrategy, RawQuad, VortexRdfError, VortexRdfStore,
};

const SPIDERMAN_TTL: &str = include_str!("../../examples/data/spiderman.ttl");
const SPIDERMAN_QUERY: &str = "SELECT ?name WHERE { <http://example.org/#spiderman> <http://xmlns.com/foaf/0.1/name> ?name } ORDER BY ?name";
const SCAN_QUERY: &str = "SELECT ?name WHERE { <http://example.org/#spiderman> <http://xmlns.com/foaf/0.1/name> ?name }";

/// Builds the Spiderman example into a `.vortex` file and returns its `file://` location.
fn vortex_store() -> (TempDir, String) {
    let temp_dir = TempDir::new().unwrap();
    let path = temp_dir.path().join("spiderman.vortex");

    let quads: Vec<Result<RawQuad, VortexRdfError>> =
        RdfParser::from_format(RdfFormat::Turtle)
            .for_slice(SPIDERMAN_TTL.as_bytes())
            .map(|quad| Ok(RawQuad::from_quad(&quad.unwrap())))
            .collect();

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let bytes = runtime.block_on(async {
        let store = VortexRdfStore::from_quads(
            futures::stream::iter(quads),
            LayoutStrategy::Dictionary,
            vec![IndexType::SecondaryByCopy],
        )
        .await
        .unwrap();
        store.to_bytes().await.unwrap()
    });
    std::fs::write(&path, bytes).unwrap();

    let location = format!("file://{}", path.to_str().unwrap());
    (temp_dir, location)
}

fn run(location: &str, extra: &[&str], command: &[&str]) -> Assert {
    let mut cmd = Command::cargo_bin("rdf-fusion").unwrap();
    cmd.args(["--storage-type", "vortex", "--location", location]);
    cmd.args(extra);
    cmd.args(command);
    cmd.assert()
}

fn stdout_of(assert: &Assert) -> &str {
    str::from_utf8(&assert.get_output().stdout).unwrap()
}

fn stderr_of(assert: &Assert) -> &str {
    str::from_utf8(&assert.get_output().stderr).unwrap()
}

#[test]
fn test_cli_vortex_query_spiderman() {
    let (_temp_dir, location) = vortex_store();
    let assert = run(&location, &[], &["query", SPIDERMAN_QUERY]).success();

    insta::assert_snapshot!(
        stdout_of(&assert),
        @r#"
    ?name
    "Spiderman"
    "Человек-паук"@ru
    "#
    );
}

#[test]
fn test_cli_vortex_query_in_memory() {
    let (_temp_dir, location) = vortex_store();
    let assert = run(
        &location,
        &["--vortex-in-memory"],
        &["query", SPIDERMAN_QUERY],
    )
    .success();

    insta::assert_snapshot!(
        stdout_of(&assert),
        @r#"
    ?name
    "Spiderman"
    "Человек-паук"@ru
    "#
    );
}

#[test]
fn test_cli_vortex_explain_shows_the_scan() {
    let (_temp_dir, location) = vortex_store();
    let assert = run(&location, &[], &["query", "--explain", SCAN_QUERY]).success();
    assert!(stdout_of(&assert).contains("VortexQuadScanExec"));
}

#[test]
fn test_cli_vortex_explain_analyze_shows_metrics() {
    let (_temp_dir, location) = vortex_store();
    let assert = run(
        &location,
        &[],
        &["query", "--explain", "--analyze", SCAN_QUERY],
    )
    .success();
    assert!(stdout_of(&assert).contains("rows_read"));
}

#[test]
fn test_cli_vortex_load_is_refused() {
    let (_temp_dir, location) = vortex_store();
    let assert = run(
        &location,
        &[],
        &["load", "file://../examples/data/spiderman.ttl"],
    )
    .failure();
    assert!(stderr_of(&assert).contains("read-only"));
}

#[test]
fn test_cli_vortex_rejects_other_encodings() {
    let (_temp_dir, location) = vortex_store();
    let assert = run(
        &location,
        &["--encoding", "plain-term"],
        &["query", SCAN_QUERY],
    )
    .failure();
    assert!(stderr_of(&assert).contains("object-id"));
}

#[test]
fn test_cli_vortex_min_rows_per_partition_from_the_environment() {
    let (_temp_dir, location) = vortex_store();
    let mut cmd = Command::cargo_bin("rdf-fusion").unwrap();
    cmd.env("RDF_FUSION_VORTEX_MIN_ROWS_PER_PARTITION", "1");
    cmd.args(["--storage-type", "vortex", "--location", &location]);
    cmd.args(["query", SPIDERMAN_QUERY]);
    let assert = cmd.assert().success();
    assert!(stdout_of(&assert).contains("Spiderman"));
}

#[test]
fn test_cli_vortex_rejects_a_bad_min_rows_per_partition() {
    let (_temp_dir, location) = vortex_store();
    for value in ["0", "many", "-3"] {
        let mut cmd = Command::cargo_bin("rdf-fusion").unwrap();
        cmd.env("RDF_FUSION_VORTEX_MIN_ROWS_PER_PARTITION", value);
        cmd.args(["--storage-type", "vortex", "--location", &location]);
        cmd.args(["query", SPIDERMAN_QUERY]);
        let assert = cmd.assert().failure();
        assert!(
            stderr_of(&assert).contains("RDF_FUSION_VORTEX_MIN_ROWS_PER_PARTITION"),
            "{value}"
        );
    }
}

#[test]
fn test_cli_vortex_in_memory_needs_the_vortex_storage() {
    let assert = Command::cargo_bin("rdf-fusion")
        .unwrap()
        .args([
            "--storage-type",
            "parquet",
            "--location",
            "memory://",
            "--vortex-in-memory",
            "query",
            SCAN_QUERY,
        ])
        .assert()
        .failure();
    assert!(stderr_of(&assert).contains("--vortex-in-memory"));
}
