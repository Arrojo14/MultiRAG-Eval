"""Tests for the arm labels, the terminal accuracy table and the markdown tables of `report`."""

from multirag_eval.evaluation.report import format_accuracy_table, render_section


def test_accuracy_table_puts_both_keys_side_by_side() -> None:
    """Each arm's line shows accuracy and interval under the original, then the corrected key."""
    row = {
        "arm": "full_context",
        "original_accuracy_share": 0.842,
        "original_ci_low_share": 0.756,
        "original_ci_high_share": 0.902,
        "corrected_accuracy_share": 0.884,
        "corrected_ci_low_share": 0.804,
        "corrected_ci_high_share": 0.934,
    }
    header, line = format_accuracy_table([row], ("original", "corrected")).splitlines()
    assert header.split() == ["arm", "original", "key", "corrected", "key"]
    assert line.split() == [
        "4M",
        "context",
        "window",
        "84.2%",
        "[75.6%,",
        "90.2%]",
        "88.4%",
        "[80.4%,",
        "93.4%]",
    ]


def test_accuracy_table_of_a_run_summary_reads_the_unprefixed_columns() -> None:
    """The empty key reads `accuracy_share` and its interval, as `summarise_run` names them."""
    row = {
        "arm": "hybrid_vertex",
        "accuracy_share": 0.5,
        "ci_low_share": 0.25,
        "ci_high_share": 0.75,
    }
    lines = format_accuracy_table([row], ("",)).splitlines()
    assert lines[1].split() == [
        "Hybrid",
        "RAG",
        "+",
        "Vertex",
        "reranker",
        "50.0%",
        "[25.0%,",
        "75.0%]",
    ]
    assert all(line == line.rstrip() for line in lines)


def test_markdown_tables_show_arm_labels_and_removed_arms_keep_their_suffix() -> None:
    """Arm columns, pair columns and an arm-keyed heading read as labels, never as ids."""
    summary = {
        "pairs": [{"a": "hybrid_decisions", "b": "jev", "diff_share": 0.5}],
        "full_context": {"cold_usd": 1.0},
    }
    lines = render_section("Results", summary, 1)
    assert "| Hybrid RAG + Decisions reranker | Arm 2a JEV (removed, R21) | 50.0% |" in lines
    assert "## 4M context window" in lines
