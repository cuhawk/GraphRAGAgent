"""CLI entry point for the 4-way document-hierarchy retrieval ablation.

Run with::

    uv run python -m benchmarks.run_doc_hierarchy_ablation \
        --csv benchmarks/doc_hierarchy_ablation.csv \
        --json benchmarks/doc_hierarchy_ablation.json \
        --chart assets/doc_hierarchy_ablation.png
"""

from __future__ import annotations

from nexusgraph.retrieval.doc_hierarchy_bench import (
    STRATEGIES,
    build_chunks_for_strategy,
    build_spec_corpus,
    format_markdown_table,
    main,
    render_ablation_chart,
    run_ablation,
    write_ablation_csv,
    write_ablation_json,
)

__all__ = [
    "STRATEGIES",
    "build_chunks_for_strategy",
    "build_spec_corpus",
    "format_markdown_table",
    "main",
    "render_ablation_chart",
    "run_ablation",
    "write_ablation_csv",
    "write_ablation_json",
]

if __name__ == "__main__":
    raise SystemExit(main())
