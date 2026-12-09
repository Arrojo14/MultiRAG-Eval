"""Run summary: shared with the dashboard API, rendered as markdown, pilot projection."""

import itertools
import statistics
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from sqlite3 import Row
from typing import Any

from multirag_eval import arms, model_calls, prices, schemas
from multirag_eval.corpus import build, financebench, rendering
from multirag_eval.corpus.tokens import TokenCounter
from multirag_eval.evaluation import metrics
from multirag_eval.store import Store

PILOT_RUN = "pilot"
# R21 dropped the JEV arms and `jev_bm25` after the full run; their stored rows are still reported.
JEV = "jev"
JEV_VERTEX = "jev_vertex"
JEV_BM25 = "jev_bm25"
JEV_ENCODE_CHUNK = "jev_encode_chunk"
JEV_ENCODE_QUERY = "jev_encode_query"
ARM_ORDER = (
    schemas.HYBRID_VERTEX,
    JEV,
    JEV_VERTEX,
    schemas.FULL_CONTEXT,
    schemas.HYBRID_DECISIONS,
    JEV_BM25,
)
# Display labels; the ids stay in the database, the summary and the CLI.
ARM_LABELS = {
    schemas.HYBRID_VERTEX: "Hybrid RAG + Vertex reranker",
    JEV: "Arm 2a JEV (removed, R21)",
    JEV_VERTEX: "Arm 2b JEV + Vertex (removed, R21)",
    schemas.FULL_CONTEXT: "4M context window",
    schemas.HYBRID_DECISIONS: "Hybrid RAG + Decisions reranker",
    JEV_BM25: "JEV + BM25 (retrieval only) (removed, R21)",
}
BUDGETS_USD = {model_calls.SUBQ: 7.0, model_calls.GOOGLE: 3.0}
# Spend methods besides the current arms: corpus-level preparation, and the removed arms' calls.
CORPUS_PREPARATION = "corpus_preparation"
EARLIER_EXPERIMENTS = "earlier_experiments"
SPEND_METHODS = (
    schemas.HYBRID_VERTEX,
    schemas.HYBRID_DECISIONS,
    schemas.FULL_CONTEXT,
    CORPUS_PREPARATION,
)
NOISE_NOTE = (
    "With N ≈ {n} questions, differences under about 10 points are within noise; see the intervals."
)
PREPARATION_NOTE = (
    "Excludes the in-session Claude sub-agent work that wrote the candidate questions "
    "(not priced or traced)."
)
# What a later arm inherits when it reuses a stage: arm -> (source arm, stages).
INHERITED = {
    JEV_VERTEX: (JEV, (JEV_ENCODE_QUERY,)),
    schemas.HYBRID_DECISIONS: (schemas.HYBRID_VERTEX, (schemas.EMBED_QUERY, schemas.HYBRID_SEARCH)),
}

_AGREEING = ("agreed", "majority", "disputed")
_JEV_CHUNK_IDS = "SELECT item_id FROM jev_vectors WHERE side = 'chunk'"
_STORED_ARMS = (
    "SELECT arm FROM answers WHERE run_id = ? UNION SELECT arm FROM retrievals WHERE run_id = ?"
)
_MS_PER_MINUTE = 60_000
_ACCURACY_WIDTH = 22
_ARM_COLUMNS = ("arm", "a", "b")

Rows = Sequence[Row]
Table = list[dict[str, Any]]
Labels = dict[str, dict[str, str | None]]
Spans = dict[tuple[str, str, str], list[metrics.PageSpan]]


@dataclass(frozen=True)
class Reference:
    """The corpus facts a summary needs besides the database.

    Args:
        manifest: The selected corpus.
        chunks: The manifest's chunks by chunk_id.
        questions: Every golden question by id.
        context_tokens: o200k tokens of the full manifest's context message: its filing blocks
            plus the framing the message adds.
    """

    manifest: schemas.Manifest
    chunks: dict[str, schemas.Chunk]
    questions: dict[str, schemas.Question]
    context_tokens: int


def load_reference(paths: build.CorpusPaths, counter: TokenCounter) -> Reference:
    """Read the manifest, its chunks and the golden questions.

    Args:
        paths: Corpus file locations.
        counter: o200k counter, for the framing of the context message.

    Returns:
        The reference data.
    """
    manifest = build.read_manifest(paths)
    chunks = {chunk.chunk_id: chunk for chunk in build.read_manifest_chunks(paths, manifest)}
    questions = financebench.load_questions(paths.raw_file(financebench.QUESTIONS_PATH))
    framing = counter.count(rendering.render_context_message([""] * len(manifest.filings)))
    context_tokens = framing + sum(filing.tokens for filing in manifest.filings)
    return Reference(manifest, chunks, {q.question_id: q for q in questions}, context_tokens)


def summarise_run(store: Store, run_id: str, reference: Reference) -> dict[str, Any]:
    """Compute every figure of the report for one run, for the arms of `read_reported_arms`.

    Rates carry the key suffix `_share` (0 to 1), money `_usd` and times `_ms`. Tables are lists
    of flat dicts, so the result is JSON-serialisable and renders generically.

    Args:
        store: The benchmark database.
        run_id: The run.
        reference: Manifest, chunks and questions (recall needs gold pages and chunk spans).

    Returns:
        `quality`, `retrieval`, `cost_latency` (`preparation`,
        `per_query`, `latency`, `stage_latency`, `full_context`, `break_even`, `year_mismatch`,
        `blocked_decisions`), `spend` and, for the pilot run, `projection`.

    Raises:
        ValueError: If the run does not exist.
    """
    scope = store.read_run(run_id)
    if scope is None:
        raise ValueError(f"run {run_id} does not exist")
    ids = scope.question_ids
    calls = store.read("SELECT * FROM calls")
    final = {
        (r["arm"], r["question_id"]): (r["label"], r["method"])
        for r in store.read("SELECT * FROM final_verdicts WHERE run_id = ?", (run_id,))
    }
    reported = read_reported_arms(store, run_id)
    answering = [arm for arm in reported if arm != JEV_BM25]
    labels = {arm: {q: final.get((arm, q), (None,))[0] for q in ids} for arm in answering}
    spans = _read_spans(store, run_id, reference.chunks)
    cost = _cost_latency(store, run_id, ids, calls, answering)
    cost["year_mismatch"] = _year_mismatch(spans, labels, ids, reference, reported)
    retrieving = [arm for arm in reported if arm != schemas.FULL_CONTEXT]
    summary = {
        "run_id": run_id,
        "question_count": len(ids),
        "quality": _quality(store, run_id, labels, final),
        "retrieval": _retrieval(spans, ids, reference, retrieving),
        "cost_latency": cost,
        "spend": summarise_spend(calls),
    }
    if run_id == PILOT_RUN:
        summary["projection"] = _project(store, calls, ids, cost["latency"], reference)
    return summary


def read_reported_arms(store: Store, run_id: str) -> list[str]:
    """List the arms a run reports, in `ARM_ORDER`.

    Args:
        store: The benchmark database.
        run_id: The run.

    Returns:
        Every arm `run` accepts, plus each dropped arm whose answers or retrievals the run
        stored.
    """
    stored = {row["arm"] for row in store.read(_STORED_ARMS, (run_id, run_id))}
    return [arm for arm in ARM_ORDER if arm in schemas.ARMS or arm in stored]


def label_arm(arm: str) -> str:
    """Return an arm's display label.

    Args:
        arm: The arm id, such as `full_context`.

    Returns:
        Its label from `ARM_LABELS`, the id itself for an unknown arm.
    """
    return ARM_LABELS.get(arm, arm)


def summarise_spend(calls: Rows) -> dict[str, Any]:
    """Sum the recorded cost of every call, in total and per method.

    Args:
        calls: Every `calls` row, of every run and the corpus-level ones.

    Returns:
        `total_usd` and `methods`, one `{method, usd}` row per `SPEND_METHODS` entry, then
        `EARLIER_EXPERIMENTS` when the removed arms cost anything.
    """
    by_method: Counter[str] = Counter()
    for call in calls:
        by_method[_spend_method(call)] += call["cost_usd"]
    methods = list(SPEND_METHODS)
    if by_method[EARLIER_EXPERIMENTS]:
        methods.append(EARLIER_EXPERIMENTS)
    return {
        "total_usd": _cost(calls),
        "methods": [{"method": method, "usd": by_method[method]} for method in methods],
    }


def write_report(summary: Mapping[str, Any], output_path: Path) -> None:
    """Write a summary as markdown: every scalar and table of it, in order.

    Args:
        summary: The result of `summarise_run`.
        output_path: The file to write, such as `data/reports/results_{run_id}.md`.
    """
    lines = render_section(f"Results for run `{summary['run_id']}`", summary, 1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def format_accuracy_table(rows: Table, keys: Sequence[str]) -> str:
    """Lay out each arm's strict accuracy and 95% Wilson interval as a plain-text table.

    Args:
        rows: One row per arm with `arm` and, per key, `{key}_accuracy_share`,
            `{key}_ci_low_share` and `{key}_ci_high_share`; the empty key reads the
            unprefixed columns of `summarise_run`'s quality rows.
        keys: The answer keys, one column each, such as `("",)` or `("original", "corrected")`.

    Returns:
        The table, a header line then one line per arm.
    """
    names = [label_arm(row["arm"]) for row in rows]
    width = max(map(len, names))
    titles = [f"{key} key" if key else "strict accuracy" for key in keys]
    lines = ["  ".join([f"{'arm':<{width}}", *(f"{t:<{_ACCURACY_WIDTH}}" for t in titles)])]
    for name, row in zip(names, rows, strict=True):
        cells = [_accuracy_cell(row, f"{key}_" if key else "") for key in keys]
        lines.append("  ".join([f"{name:<{width}}", *cells]))
    return "\n".join(line.rstrip() for line in lines)


def judge_agreement(methods: Counter[str]) -> float | None:
    """Give the share of judged answers on which Opus and Sonnet agreed.

    Args:
        methods: How many final labels each resolution method gave.

    Returns:
        Agreed over agreed, majority and disputed; None when nothing was judged.
    """
    judged = sum(methods[method] for method in _AGREEING)
    return methods["agreed"] / judged if judged else None


def _accuracy_cell(row: Mapping[str, Any], prefix: str) -> str:
    """Format one accuracy with its interval, such as `78.9% [70.1%, 85.6%]`."""
    accuracy, low, high = (
        row[f"{prefix}{name}_share"] for name in ("accuracy", "ci_low", "ci_high")
    )
    return f"{accuracy:>6.1%} [{low:.1%}, {high:.1%}]".ljust(_ACCURACY_WIDTH)


def _quality(
    store: Store, run_id: str, labels: Labels, final: Mapping[tuple[str, str], tuple[str, str]]
) -> dict[str, Any]:
    """Accuracy with Wilson intervals, label breakdown, paired bootstraps, judge agreement."""
    rows, pairs, methods = [], [], Counter()
    for arm in labels:
        values = list(labels[arm].values())
        low, high = metrics.wilson_interval(values.count("correct"), len(values))
        counts = Counter(method for (a, _), (_, method) in final.items() if a == arm)
        methods += counts
        shares = {f"{k}_share": v for k, v in metrics.label_breakdown(values).items()}
        rows.append(
            {"arm": arm, "accuracy_share": metrics.strict_accuracy(values)}
            | {"ci_low_share": low, "ci_high_share": high, **shares}
            | {"judges_agree_share": judge_agreement(counts)}
        )
    for a, b in itertools.combinations(labels, 2):
        result = metrics.paired_bootstrap(
            *[[v == "correct" for v in labels[arm].values()] for arm in (a, b)]
        )
        pairs.append(
            {"a": a, "b": b, "diff_share": result.diff}
            | {"ci_low_share": result.ci_low, "ci_high_share": result.ci_high}
        )
    tiebreaks = store.read(
        "SELECT COUNT(*) FROM verdicts WHERE run_id = ? AND round = 'tiebreak'", (run_id,)
    )[0][0]
    return {
        "note": NOISE_NOTE.format(n=len(labels[schemas.HYBRID_VERTEX])),
        "judges_agree_share": judge_agreement(methods),
        "tiebreak_verdicts": tiebreaks,
        "disputed": methods["disputed"],
        "arms": rows,
        "pairs": pairs,
    }


def _read_spans(store: Store, run_id: str, chunks: Mapping[str, schemas.Chunk]) -> Spans:
    """Read the stored retrievals as page spans per `(arm, question_id, stage)`, best first."""
    spans: Spans = defaultdict(list)
    query = "SELECT * FROM retrievals WHERE run_id = ? ORDER BY rank"
    for row in store.read(query, (run_id,)):
        chunk = chunks[row["chunk_id"]]
        span = metrics.PageSpan(chunk.doc_name, chunk.page_start, chunk.page_end)
        spans[(row["arm"], row["question_id"], row["stage"])].append(span)
    return spans


def _depth(
    spans: Spans, ref: Reference, ids: Sequence[str], arm: str, stage: str
) -> tuple[float | None, float | None]:
    """Mean recall@k and hit rate@k, k by stage, over the questions whose stage is stored."""
    k = arms.CANDIDATE_COUNT if stage == arms.CANDIDATES else arms.CONTEXT_COUNT
    found = [q for q in ids if (arm, q, stage) in spans]
    if not found:
        return None, None
    gold = {q: ref.questions[q].gold_pages for q in found}
    recalls = [metrics.recall_at_k(gold[q], spans[(arm, q, stage)], k) for q in found]
    hits = [metrics.hit_at_k(gold[q], spans[(arm, q, stage)], k) for q in found]
    return statistics.fmean(recalls), statistics.fmean(hits)


def _retrieval(
    spans: Spans, ids: Sequence[str], ref: Reference, retrieving: Sequence[str]
) -> Table:
    """Recall and hit rate at both depths for the retrieval arms."""
    rows = []
    for arm in retrieving:
        r10, h10 = _depth(spans, ref, ids, arm, arms.CANDIDATES)
        r5, h5 = _depth(spans, ref, ids, arm, arms.CONTEXT)
        n = sum((arm, q, arms.CANDIDATES) in spans for q in ids)
        rows.append(
            {"arm": arm, "n": n, "recall_at_10_share": r10, "hit_at_10_share": h10}
            | {"recall_at_5_share": r5, "hit_at_5_share": h5}
        )
    return rows


def _year_mismatch(
    spans: Spans, labels: Labels, ids: Sequence[str], ref: Reference, reported: Sequence[str]
) -> Table:
    """Accuracy and recall@10 on questions naming only years other than their filing's."""
    periods = {f.doc_name: f.doc_period for f in ref.manifest.filings}
    asked = [ref.questions[q] for q in ids]
    flagged = [
        x.question_id for x in asked if metrics.is_year_mismatch(x.question, periods[x.doc_name])
    ]
    subsets = {"year_mismatch": flagged, "others": [q for q in ids if q not in flagged]}
    rows = []
    for arm, (name, members) in itertools.product(reported, subsets.items()):
        given = [labels[arm][q] for q in members] if arm in labels else None
        accuracy = None if given is None else metrics.strict_accuracy(given)
        recall = _depth(spans, ref, members, arm, arms.CANDIDATES)[0]
        rows.append(
            {"arm": arm, "subset": name, "n": len(members)}
            | {"accuracy_share": accuracy, "recall_at_10_share": recall}
        )
    return rows


def _cost_latency(
    store: Store, run_id: str, ids: Sequence[str], calls: Rows, answering: Sequence[str]
) -> dict[str, Any]:
    """Preparation, per-query cost, latency, arm-3 warm-ups, break-even and blocked share."""
    run_calls = [c for c in calls if c["run_id"] == run_id]
    full_context = _full_context(run_calls)
    preparation = _preparation(calls, full_context["cold_call_usd"] or 0.0, answering)
    answers = store.read("SELECT * FROM answers WHERE run_id = ?", (run_id,))
    per_query, latency, stages = _per_query(run_calls, answers, ids, answering)
    prep = {r["arm"]: r["preparation_usd"] for r in preparation}
    perq = {r["arm"]: r["per_query_usd"] for r in per_query}
    pilot_note = "Corpus preparation so far (the pilot's filings only). " * (run_id == PILOT_RUN)
    break_even = [
        {"a": a, "b": b, "queries": metrics.break_even_queries(prep[a], perq[a], prep[b], perq[b])}
        for a, b in itertools.combinations(answering, 2)
    ]
    return {
        "preparation_note": pilot_note + PREPARATION_NOTE,
        "full_context": full_context,
        "preparation": preparation,
        "per_query": per_query,
        "latency": latency,
        "stage_latency": stages,
        "break_even": break_even,
        "blocked_decisions": _blocked(store),
    }


def _cost(calls: Rows) -> float:
    """Sum the cost of calls."""
    return sum(c["cost_usd"] for c in calls)


def _ok(calls: Rows) -> list[Row]:
    """Pick the successful calls."""
    return [c for c in calls if c["status"] == schemas.STATUS_OK]


def _rewarms(calls: Rows) -> list[Row]:
    """Pick the successful re-warms: their cost and count have their own lines."""
    return [c for c in _ok(calls) if c["phase"] == schemas.CACHE_REWARM]


def _preparation(calls: Rows, cold_call_usd: float, answering: Sequence[str]) -> Table:
    """Preparation cost per arm, with the attributed `embed_sample` line."""
    corpus = [c for c in calls if c["run_id"] is None]

    def stages(*names: str) -> float:
        return _cost([c for c in corpus if c["stage"] in names])

    sample = stages(schemas.EMBED_SAMPLE)
    hybrid = sample + stages(schemas.EMBED_CHUNKS)
    jev = sample + stages(schemas.MINE_PROBE, schemas.MINE_EMBED, JEV_ENCODE_CHUNK)
    totals = {
        schemas.HYBRID_VERTEX: hybrid,
        JEV: jev,
        JEV_VERTEX: jev,
        schemas.HYBRID_DECISIONS: hybrid,
        schemas.FULL_CONTEXT: cold_call_usd,
    }
    attributed = (JEV, JEV_VERTEX)
    return [
        {"arm": arm, "preparation_usd": totals[arm]}
        | {"attributed_embed_sample_usd": sample if arm in attributed else None}
        for arm in answering
    ]


def _per_query(
    run_calls: Rows, answers: Rows, ids: Sequence[str], answering: Sequence[str]
) -> tuple[Table, Table, Table]:
    """Per-query cost, end-to-end latency and per-stage medians, inherited stages included."""
    own = defaultdict(list)
    for call in run_calls:
        if call["phase"] == schemas.QUERY:
            own[(call["arm"], call["question_id"])].append(call)
    costs, latencies, stages = [], [], []
    for arm in answering:
        source, names = INHERITED.get(arm, (arm, ()))
        spend, extra_ms, by_stage = Counter(), {}, defaultdict(list)
        for q in ids:
            done = {c["stage"] for c in own[(arm, q)]}
            inherited = [c for c in own[(source, q)] if c["stage"] in set(names) - done]
            extra_ms[q] = sum(c["duration_ms"] for c in inherited)
            for call in own[(arm, q)] + inherited:
                spend[call["provider"]] += call["cost_usd"]
            for call in own[(arm, q)]:
                by_stage[call["stage"]].append(call["duration_ms"])
        n = max(len(ids), 1)
        costs.append(
            {"arm": arm, "per_query_usd": sum(spend.values()) / n}
            | {f"{provider}_usd": spend[provider] / n for provider in BUDGETS_USD}
        )
        warm = [
            a["e2e_ms"] + extra_ms.get(a["question_id"], 0.0)
            for a in answers
            if a["arm"] == arm and not a["error"] and a["cache_state"] != schemas.STATE_REWARM
        ]
        latencies.append(
            {"arm": arm, "warm_n": len(warm), "median_ms": metrics.median(warm)}
            | {"p95_ms": metrics.nearest_rank_p95(warm)}
        )
        stages += [
            {"arm": arm, "stage": s, "median_ms": metrics.median(d)} for s, d in by_stage.items()
        ]
    return costs, latencies, stages


def _full_context(run_calls: Rows) -> dict[str, Any]:
    """The `full_context` cold warm-up (the run's first successful one) and its re-warms."""
    done = [c for c in _ok(run_calls) if c["arm"] == schemas.FULL_CONTEXT]
    cold = next(
        (c for c in done if c["phase"] == schemas.PREPARATION and c["stage"] == schemas.WARM_CACHE),
        None,
    )
    rewarms = _rewarms(done)
    return {
        "cold_call_ms": cold["duration_ms"] if cold else None,
        "cold_call_usd": cold["cost_usd"] if cold else None,
        "rewarm_count": len(rewarms),
        "rewarm_usd": _cost(rewarms),
    }


def _blocked(store: Store) -> Table:
    """Blocked share of the Decisions rows, per stage."""
    rows = store.read(
        "SELECT stage, COUNT(*) AS total, SUM(status = 'blocked') AS blocked FROM calls"
        " WHERE model = ? GROUP BY stage ORDER BY stage",
        (model_calls.DECISIONS_MODEL,),
    )
    return [dict(r) | {"blocked_share": r["blocked"] / r["total"]} for r in rows]


def _spend_method(call: Row) -> str:
    """Name the method a call's cost counts under."""
    if call["arm"] not in schemas.ARMS:
        return EARLIER_EXPERIMENTS
    return CORPUS_PREPARATION if call["run_id"] is None else call["arm"]


def _project(
    store: Store, calls: Rows, ids: Sequence[str], latency: Table, ref: Reference
) -> dict[str, Any]:
    """Project the full run's spend and wall time from the pilot, formulas shown."""
    full_n = ref.manifest.question_count
    answering = [row["arm"] for row in latency]
    embedded = store.read_embedded_chunk_ids()
    todo = {schemas.EMBED_CHUNKS: sum(c not in embedded for c in ref.chunks)}
    if JEV in answering:
        encoded = {row["item_id"] for row in store.read(_JEV_CHUNK_IDS)}
        todo[JEV_ENCODE_CHUNK] = sum(c not in encoded for c in ref.chunks)
    items, wall = [], []
    for stage, remaining in todo.items():
        rows = [c for c in calls if c["stage"] == stage and c["status"] != schemas.STATUS_ERROR]
        count = sum(c["items"] for c in rows) or 1
        unit, ms = _cost(rows) / count, sum(c["duration_ms"] for c in rows) / count
        formula = f"{remaining} chunks x ${unit:.8f} per item"
        items.append(_item(stage, model_calls.GOOGLE, formula, remaining * unit))
        formula = f"{remaining} chunks x {ms:.0f} ms, calls in series"
        wall.append(_wall(stage, formula, remaining * ms))
    # Each arm's own query-phase calls only: inherited stages are projected under the arm that pays.
    pilot = [c for c in calls if c["run_id"] == PILOT_RUN and c["phase"] == schemas.QUERY]
    for arm in (arm for arm in answering if arm != schemas.FULL_CONTEXT):
        for provider in BUDGETS_USD:
            own = [c for c in pilot if c["arm"] == arm and c["provider"] == provider]
            if usd := _cost(own) / max(len(ids), 1):
                formula = f"{full_n} x ${usd:.6f} pilot cost per query"
                items.append(_item(f"{label_arm(arm)} queries", provider, formula, full_n * usd))
    for row in latency:
        ms = row["median_ms"] or 0.0
        formula = f"{full_n} x {ms:.0f} ms median end to end"
        wall.append(_wall(f"{label_arm(row['arm'])} queries", formula, full_n * ms))
    extra, inputs = _project_arm_three(calls, ref, items)
    totals = []
    for provider, budget in BUDGETS_USD.items():
        spent = _cost([c for c in calls if c["provider"] == provider])
        projected = sum(i["projected_usd"] for i in items if i["provider"] == provider)
        total = spent + projected
        worst = total + (extra if provider == model_calls.SUBQ else 0.0)
        totals.append(
            {"provider": provider, "spent_usd": spent, "projected_usd": projected}
            | {"total_usd": total, "budget_usd": budget, "worst_case_total_usd": worst}
        )
    return {"inputs": inputs, "items": items, "totals": totals, "wall_time": wall}


def _project_arm_three(calls: Rows, ref: Reference, items: Table) -> tuple[float, dict[str, Any]]:
    """Add arm 3's warm-up and questions to the items; return the extra cost if caching fails."""
    manifest, tokens = ref.manifest, ref.context_tokens
    full_n = manifest.question_count
    sent = [c for c in _ok(calls) if c["arm"] == schemas.FULL_CONTEXT and c["o200k_tokens"]]
    ratio = max(
        (c["tokens_in"] / c["o200k_tokens"] for c in sent), default=manifest.subq_ratio or 0.0
    )
    asked = [c for c in sent if c["phase"] == schemas.QUERY and c["stage"] == schemas.SUBQ_ANSWER]
    cached = sum(c["tokens_cached"] for c in asked) / (sum(c["tokens_in"] for c in asked) or 1)
    output = statistics.fmean(c["tokens_out"] for c in asked) if asked else 0.0
    prompt, input_rate = ratio * tokens, prices.SUBQ_INPUT_USD_PER_TOKEN
    rate = (1 - cached) * input_rate + cached * prices.SUBQ_CACHED_INPUT_USD_PER_TOKEN
    answer = prompt * rate + output * prices.SUBQ_OUTPUT_USD_PER_TOKEN
    uncached = prompt * input_rate + output * prices.SUBQ_OUTPUT_USD_PER_TOKEN
    warm = f"R {ratio:.3f} x {tokens} o200k tokens x ${input_rate:.2e}"
    name = label_arm(schemas.FULL_CONTEXT)
    items.append(_item(f"{name} warm-up", model_calls.SUBQ, warm, prompt * input_rate))
    formula = f"{full_n} x ${answer:.4f} at the pilot's cached share"
    items.append(_item(f"{name} queries", model_calls.SUBQ, formula, full_n * answer))
    inputs = {"full_run_questions": full_n, "full_context_o200k_tokens": tokens}
    inputs |= {"subq_ratio": ratio, "pilot_cached_share": cached, "mean_output_tokens": output}
    return full_n * (uncached - answer), inputs


def _item(name: str, provider: str, formula: str, usd: float) -> dict[str, Any]:
    """One projected spend line."""
    return {"item": name, "provider": provider, "formula": formula, "projected_usd": usd}


def _wall(step: str, formula: str, ms: float) -> dict[str, Any]:
    """One projected wall-time line, from the step's total milliseconds."""
    return {"step": step, "formula": formula, "minutes": ms / _MS_PER_MINUTE}


def render_section(title: str, node: Any, level: int) -> list[str]:
    """Render a markdown section: a dict as bullets then sub-sections, a list of dicts as a table.

    Args:
        title: The section heading.
        node: A dict of scalars, tables and sub-dicts, or a table (a list of flat dicts).
        level: The heading level, 1 for `#`.

    Returns:
        The section's lines, starting with a blank line and the heading.
    """
    lines = ["", f"{'#' * level} {title}", ""]
    if isinstance(node, list):
        return lines + (_table(node) if node else ["(none)"])
    scalars = {k: v for k, v in node.items() if not isinstance(v, list | dict)}
    lines += [f"- {k.replace('_', ' ')}: {_fmt(k, v)}" for k, v in scalars.items()]
    for key, value in node.items():
        if key not in scalars:
            heading = ARM_LABELS.get(key) or key.replace("_", " ").capitalize()
            lines += render_section(heading, value, level + 1)
    return lines


def _table(rows: Table) -> list[str]:
    """Render flat dicts as a markdown table with the first row's keys as columns."""
    keys = list(rows[0])
    lines = ["| " + " | ".join(k.replace("_", " ") for k in keys) + " |", "|" + "---|" * len(keys)]
    return lines + ["| " + " | ".join(_fmt(k, row.get(k)) for k in keys) + " |" for row in rows]


def _fmt(key: str, value: Any) -> str:
    """Format a cell: an arm by its label, a figure by its key suffix (`_share`, `_usd`, `_ms`)."""
    if value is None:
        return "-"
    if key in _ARM_COLUMNS:
        return label_arm(value)
    if key.endswith("_share"):
        return f"{value:.1%}"
    if key.endswith("_usd"):
        return f"${value:.4f}"
    if key.endswith("_ms"):
        return f"{value:,.0f}"
    return f"{value:.4g}" if isinstance(value, float) else str(value)
