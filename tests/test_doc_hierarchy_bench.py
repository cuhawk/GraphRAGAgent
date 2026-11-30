"""Tests for the 4-way document-hierarchy retrieval ablation (doc-hierarchy-bench)."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

from nexusgraph.retrieval.doc_hierarchy_bench import (
    STRATEGIES,
    build_chunks_for_strategy,
    build_spec_corpus,
    format_markdown_table,
    main,
    run_ablation,
    write_ablation_csv,
    write_ablation_json,
)


def test_spec_corpus_has_at_least_40_hierarchical_queries() -> None:
    docs, queries = build_spec_corpus()
    assert len(docs) == 6
    assert sum(len(doc.sections) for doc in docs) == 54
    assert len(queries) >= 40
    categories = {q.category for q in queries}
    assert categories == {
        "scoped_subsection",
        "nested_table_lookup",
        "deep_breadcrumb_disambiguation",
        "cross_section_dependency",
    }


def test_flat_markdown_h2_reproduces_docling_1023_hierarchy_collapse() -> None:
    docs, _ = build_spec_corpus()
    chunks = build_chunks_for_strategy(docs, "flat_markdown_h2")
    assert chunks
    # Every chunk in docling#1023 H2-collapsed mode loses parent H1/H2 nesting (depth <= 1).
    assert all(" > " not in c.emitted_breadcrumb for c in chunks)


def test_hierarchy_breadcrumb_chunks_preserves_full_paths_and_table_headers() -> None:
    docs, _ = build_spec_corpus()
    chunks = build_chunks_for_strategy(docs, "hierarchy_breadcrumb_chunks")
    deep_chunks = [c for c in chunks if len(c.emitted_breadcrumb.split(" > ")) == 3]
    assert len(deep_chunks) >= 54
    table_chunks = [c for c in deep_chunks if c.has_table]
    assert len(table_chunks) >= 54
    assert all(" > Table\n\n" in c.indexed_text for c in table_chunks)
    assert all(
        "| Parameter | Mode | Default | Hard Cap | Recovery Action |" in c.raw_text
        for c in table_chunks
    )


def test_hierarchy_chunks_extract_cross_section_dependency_edges() -> None:
    docs, _ = build_spec_corpus()
    chunks = build_chunks_for_strategy(docs, "hierarchy_plus_hybrid_graph")
    refs = [ref for c in chunks for ref in c.outgoing_refs]
    assert len(refs) >= 11
    assert any("Replication Protocol > Write Quorum" in ref for ref in refs)


def test_four_way_ablation_shows_hierarchy_and_graph_improvements() -> None:
    report = run_ablation(n_resamples=300, seed=42)
    by_strat = {r["strategy"]: r for r in report["results"]}
    assert tuple(by_strat.keys()) == STRATEGIES

    flat_512 = by_strat["flat_fixed_512"]
    flat_h2 = by_strat["flat_markdown_h2"]
    hier = by_strat["hierarchy_breadcrumb_chunks"]
    graph = by_strat["hierarchy_plus_hybrid_graph"]

    # Preserving full H1 > H2 > H3 breadcrumbs beats both collapsed baselines
    assert hier["section_attribution_acc"] > flat_h2["section_attribution_acc"]
    assert hier["section_attribution_acc"] > flat_512["section_attribution_acc"]
    assert hier["mrr_at_10"] > flat_h2["mrr_at_10"]

    # Adding hybrid reranking + structural cross-section graph beats chunk-only breadcrumbs
    assert graph["recall_at_5"] >= hier["recall_at_5"]
    assert graph["ndcg_at_10"] > hier["ndcg_at_10"]
    assert graph["section_attribution_acc"] >= hier["section_attribution_acc"]

    # Specifically improves cross-section dependency recall via graph traversal
    cat_hier = report["by_category"]["hierarchy_breadcrumb_chunks"]["cross_section_dependency"]
    cat_graph = report["by_category"]["hierarchy_plus_hybrid_graph"]["cross_section_dependency"]
    assert cat_graph["recall_at_5"] > cat_hier["recall_at_5"]


def test_bootstrap_confidence_intervals_are_ordered_and_bounded() -> None:
    report = run_ablation(n_resamples=300, seed=42)
    metric_keys = (
        ("recall_at_5", "recall_at_5_ci_low", "recall_at_5_ci_high"),
        ("mrr_at_10", "mrr_at_10_ci_low", "mrr_at_10_ci_high"),
        ("ndcg_at_10", "ndcg_at_10_ci_low", "ndcg_at_10_ci_high"),
        ("section_attribution_acc", "section_attribution_ci_low", "section_attribution_ci_high"),
    )
    for row in report["results"]:
        for key, lo_key, hi_key in metric_keys:
            val = row[key]
            lo = row[lo_key]
            hi = row[hi_key]
            assert 0.0 <= lo <= val <= hi <= 1.0
        assert row["median_latency_ms"] > 0.0
        assert row["p95_latency_ms"] >= row["median_latency_ms"]


def test_ablation_ranking_and_bootstrap_are_deterministic() -> None:
    r1 = run_ablation(n_resamples=200, seed=99)
    r2 = run_ablation(n_resamples=200, seed=99)
    for a, b in zip(r1["results"], r2["results"], strict=True):
        for field in (
            "recall_at_5",
            "recall_at_5_ci_low",
            "recall_at_5_ci_high",
            "mrr_at_10",
            "ndcg_at_10",
            "section_attribution_acc",
        ):
            assert a[field] == b[field]


def test_writers_emit_valid_csv_json_and_markdown(tmp_path: Path) -> None:
    report = run_ablation(n_resamples=200, seed=42)
    csv_path = tmp_path / "ablation.csv"
    json_path = tmp_path / "ablation.json"
    write_ablation_csv(report, csv_path)
    write_ablation_json(report, json_path)

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4
    assert [r["strategy"] for r in rows] == list(STRATEGIES)

    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded["queries"] == 48
    md = format_markdown_table(report)
    assert "hierarchy_plus_hybrid_graph" in md


def test_cli_runs_and_writes_csv_and_json(tmp_path: Path) -> None:
    csv_path = tmp_path / "cli.csv"
    json_path = tmp_path / "cli.json"
    rc = main(
        ["--resamples", "150", "--seed", "7", "--csv", str(csv_path), "--json", str(json_path)]
    )
    assert rc == 0
    assert csv_path.is_file()
    assert json_path.is_file()


def test_benchmarks_wrapper_exposes_run_ablation() -> None:
    script = Path(__file__).resolve().parents[1] / "benchmarks" / "run_doc_hierarchy_ablation.py"
    spec = importlib.util.spec_from_file_location("run_doc_hierarchy_ablation", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.STRATEGIES == STRATEGIES
    assert callable(mod.run_ablation)
