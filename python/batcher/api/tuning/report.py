"""What Batcher has learned from the queries it ran, for the dashboard's Learning page.

Core measures every operator, and Kyber and the tuning loops keep what they conclude in the
`MetadataHub`. This gathers it for a person to read: how good the row estimates are, what is known
about each table and column, which strategies won, and every stored entry besides.

Some of it is the data itself: a column's smallest and most common values, or the bound of a top-N.
Those are left out unless the caller asks for them.
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections import defaultdict
from collections.abc import Iterator
from statistics import median
from typing import TYPE_CHECKING, Any

from batcher._internal.humanize.redaction import entry_name, relation_name, uri_without_secrets
from batcher.kyber.column_tables import (
    AVG_BYTES_KEY,
    MCV_KEY,
    NDV_KEY,
    QUANTILES_KEY,
    ROW_BYTES_KEY,
    STATS_NAMESPACE,
)
from batcher.kyber.correction import correction_factor

if TYPE_CHECKING:
    from batcher.config import Config, CostCoefficients, OptimizerConfig
    from batcher.metadata import MetadataHub

__all__ = ["learned_entries", "learning_report"]

_MAX_SHAPES = 500
_MAX_TABLES = 200
_MAX_ENTRIES = 500
_MAX_VALUE = 2_000
#: An estimate this close to the truth would not have changed a plan.
_CLOSE = 2.0
_TREND_POINTS = 12
_TREND_LEAST = 10

#: What each family of entries holds. Matched by the longest prefix.
_ABOUT = {
    STATS_NAMESPACE: "Rows each query shape returned, and per-column statistics",
    "io.source_stats": "Size, row count and column statistics of each table",
    "io.throughput_mbps": "How fast each kind of storage was read",
    "tuning.join_arm": "How long each join strategy took, per million rows",
    "tuning.join_cold": "Join shapes that have completed a first run",
    "tuning.adaptive_route_cold": "Execution routes that have had a warm-up run",
    "tuning.adaptive_route": "Whether planning in stages or all at once was faster",
    "tuning.partition_rows": "Rows each shape sends through a shuffle",
    "tuning.group_reduction": "How far each group-by shrinks its input",
    "tuning.topn_kth": "The last value each top-N kept, used to skip data next time",
    "tuning.broadcast_xover": "The size up to which copying a join input to every worker wins",
    "tuning.sortmerge_xover": "The size from which a sort-merge join wins",
    "udf.row_seconds": "What each Python function costs per row",
    "udf": "How each Python function runs best: threads, processes and batch size",
    "gpu": "When a device is faster than the CPU",
    "ml": "Batch sizes and device memory for model inference",
    "carbonite": "How memory pressure and shuffle windows behaved",
    "dist": "How each shuffle's keys were spread",
    "risk": "Machines and devices where work kept failing",
}
#: Families that hold only timings, counts and choices.
_MEASUREMENTS = (
    "io.throughput_mbps",
    "tuning.join_",
    "tuning.adaptive_route",
    "tuning.partition_rows",
    "tuning.group_reduction",
    "tuning.broadcast_xover",
    "tuning.sortmerge_xover",
    "udf",
    "gpu",
    "ml.",
    "carbonite.",
    "risk.",
)
#: The parts of a column's statistics that are values from the data.
_VALUES = ("min", "max", "quantiles", "mcv", "total_sum", "mean")


def learning_report(config: Config, show_values: bool = False) -> dict[str, Any] | None:
    """Everything the store queries are using has learned, summarized for the Learning page.

    It only reads: nothing a running query depends on is changed or recomputed.

    Args:
        config: What the queries run under. The active config belongs to a thread, and this is asked
            from another one.
        show_values: Include statistics that are values from the data.

    Returns:
        JSON-encodable sections: ``store``, ``totals``, ``estimates``, ``shapes``, ``joins``,
        ``routes``, ``tables``, ``speeds``, ``costs`` and ``families``.
        None before any query has run.
    """
    from batcher.core.runtime import live_hub

    live = live_hub()
    if live is None:
        return None
    hub, backend, address = live
    measured = list(hub.op_stats_with_signature())
    stored = hub.learned_params()
    latest = {row["signature"]: row for row in measured}
    shapes, tables = _shapes(stored, latest), _tables(stored, show_values)
    return {
        "store": {
            "backend": backend,
            "durable": not hub.in_process and address != ":memory:",
            # The store that was asked for could not be opened.
            "failed": hub.in_process and backend != "in_process",
            "location": uri_without_secrets(address or ""),
        },
        "totals": {
            "measured": len(measured),
            "shapes": len(shapes),
            "tables": len(tables),
            "columns": sum(len(t["columns"]) for t in tables),
            "entries": sum(map(len, stored.values())),
        },
        "estimates": _estimates(measured, config.optimizer),
        "shapes": shapes[:_MAX_SHAPES],
        "joins": _joins(stored),
        "routes": _routes(stored, latest),
        "tables": tables[:_MAX_TABLES],
        "speeds": _speeds(hub),
        "costs": _costs(hub, config.optimizer.cost_coeffs),
        "families": _families(stored),
        "values_shown": show_values,
    }


def learned_entries(family: str, show_values: bool = False) -> dict[str, Any]:
    """The raw stored entries of one family, for somebody who wants to see exactly what is kept.

    Args:
        family: A name from the report's ``families``.
        show_values: Include values that can hold data.

    Returns:
        ``{"family", "total", "entries"}``, each entry a key and its value as text. A value that
        can hold data is None unless `show_values`.
    """
    from batcher.core.runtime import live_hub

    live = live_hub()
    stored = live[0].learned_params() if live else {}
    found = [
        (entry_name(f"{namespace.partition(':')[2]}\x1f{key}"), key, value)
        for namespace, entries in stored.items()
        if _family(namespace) == family
        for key, value in entries.items()
    ]
    return {
        "family": family,
        "total": len(found),
        "entries": [
            {
                "key": name,
                "value": _text(value) if show_values or not _holds_data(family, key) else None,
            }
            for name, key, value in sorted(found, key=lambda e: e[:2])[:_MAX_ENTRIES]
        ],
    }


def _holds_data(family: str, key: str) -> bool:
    """Whether an entry can hold values from the data. Anything not known to be safe may."""
    if family == STATS_NAMESPACE:
        return key in (QUANTILES_KEY, MCV_KEY)
    return not family.startswith(_MEASUREMENTS)


def _clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {entry_name(str(key)): _clean(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clean(item) for item in value]
    return uri_without_secrets(value) if isinstance(value, str) else value


def _text(value: Any) -> str:
    text = json.dumps(_clean(value), default=str)
    return text if len(text) <= _MAX_VALUE else f"{text[:_MAX_VALUE]}..."


def _family(namespace: str) -> str:
    """A namespace without the machine it was measured on, or the one table it is about."""
    return namespace.partition("@")[0].partition(":")[0]


# --- how good the row estimates are --------------------------------------------------------------


def _miss(row: dict[str, Any]) -> float:
    """How far an estimate was off, as a factor of at least 1 in either direction."""
    actual, guess = max(row["n_actual"], 1), max(row["n_estimated"], 1)
    return max(actual / guess, guess / actual)


def _estimates(measured: list[dict[str, Any]], settings: OptimizerConfig) -> dict[str, Any]:
    """Estimates against what was measured: overall, over time, and per operator shape."""
    judged = [r for r in measured if r.get("n_estimated", 0) > 0]
    misses = [_miss(r) for r in judged]
    size = max(_TREND_LEAST, -(-len(misses) // _TREND_POINTS))
    parts = [misses[i : i + size] for i in range(0, len(misses), size)]
    by_shape: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in judged:
        by_shape[row["signature"]].append(row)
    shapes = [
        {
            "signature": signature,
            "kind": rows[-1]["kind"],
            "seen": len(rows),
            "expected": rows[-1]["n_estimated"],
            "actual": rows[-1]["n_actual"],
            "miss": _miss(rows[-1]),
            "first_miss": _miss(rows[0]),
            "correction": _correction(rows, settings),
            **_where(rows[-1]),
        }
        for signature, rows in by_shape.items()
    ]
    shapes.sort(key=lambda s: -s["miss"])
    return {
        "judged": len(judged),
        "close": sum(m <= _CLOSE for m in misses),
        "far": sum(m >= 10 for m in misses),
        "trend": [
            {"seen": len(part), "close": sum(m <= _CLOSE for m in part) / len(part)}
            for part in parts
        ],
        "shapes": shapes[:_MAX_SHAPES],
        "total": len(shapes),
    }


def _correction(rows: list[dict[str, Any]], settings: OptimizerConfig) -> float | None:
    """What the optimizer multiplies the next estimate of a shape by, or None for too few runs.

    Worked out here from the same measurements. The optimizer keeps its own running copy, which
    only its planning may touch.
    """
    least, window = (
        settings.cardinality_correction_min_samples,
        settings.cardinality_correction_window,
    )
    logs = [math.log(r["n_actual"] / r["n_estimated"]) for r in rows if r["n_actual"] > 0]
    if least <= 0 or window <= 0 or len(logs) < least:
        return None
    return correction_factor(logs[-window:], least, settings.cardinality_correction_max_factor)


def _where(row: dict[str, Any] | None) -> dict[str, Any]:
    """The run and step a measurement came from, so the page can link to it."""
    return {"run": row["query_id"], "op": row["op_id"]} if row else {"run": "", "op": None}


# --- what is known about query shapes, joins and tables ------------------------------------------


def _shapes(stored: dict[str, dict], latest: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Per plan shape: the rows it returns, and how far it shrinks its input."""
    learned = stored.get(STATS_NAMESPACE, {})
    known = {key: entry for key, entry in learned.items() if not key.startswith("filters:")}
    # A plan that ends in a filter is filed with the others over the same columns.
    for key, family in learned.items():
        if key.startswith("filters:") and isinstance(family, dict):
            known |= family
    kept = stored.get("tuning.group_reduction", {})
    out = [
        {
            "signature": key,
            "kind": (latest.get(key) or {}).get("kind", ""),
            "rows": entry["rows"],
            "seen": entry.get("n_obs", 0),
            "kept": (kept.get(key) or {}).get("ratio"),
            **_where(latest.get(key)),
        }
        for key, entry in known.items()
        if isinstance(entry, dict) and "rows" in entry
    ]
    return sorted(out, key=lambda s: -s["seen"])


def _joins(stored: dict[str, dict]) -> list[dict[str, Any]]:
    """Per join shape: what each strategy that has been tried cost."""
    from batcher.metadata.outcome_context import outcome_keys

    # The shape's own key, which holds every run of it whatever its size.
    shapes = {outcome_keys(s)[-1]: s for s in stored.get("tuning.join_cold_v1", {})}
    return [
        {"signature": shapes[key], "arms": arms, "cluster": cluster}
        for key, arms, cluster in _timed(stored, "tuning.join_arm_v3")
        if key in shapes
    ][:_MAX_SHAPES]


def _routes(stored: dict[str, dict], latest: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Per plan shape: how long it took planned at once and planned in stages."""
    return [
        {
            "signature": key,
            "kind": (latest.get(key) or {}).get("kind", ""),
            "arms": arms,
            "cluster": cluster,
            **_where(latest.get(key)),
        }
        for key, arms, cluster in _timed(stored, "tuning.adaptive_route_v1")
    ][:_MAX_SHAPES]


def _timed(
    stored: dict[str, dict], family: str
) -> Iterator[tuple[str, list[dict[str, Any]], bool]]:
    """Each entry's key, the strategies timed, and whether a cluster ran them.

    One machine's times say nothing about another's, so what other kinds of machine measured by
    themselves is left out. A cluster's workers can be of any kind, so its entries are kept apart.
    """
    from batcher.metadata.hardware_scope import scoped

    here = scoped(family)
    for namespace, entries in stored.items():
        cluster = _family(namespace) == family and namespace.endswith("+fleet")
        if cluster or namespace == here:
            for key, entry in entries.items():
                if arms := _arms(entry):
                    yield key, arms, cluster


def _arms(entry: Any) -> list[dict[str, Any]]:
    """The strategies tried and their mean cost, cheapest first. Older runs count for less."""
    if not isinstance(entry, dict):
        return []
    arms = [
        {"name": name, "mean": state["mean"], "weight": state["n"]}
        for name, state in entry.items()
        if isinstance(state, dict) and state.get("n", 0) > 0
    ]
    return sorted(arms, key=lambda a: a["mean"])


def _tables(stored: dict[str, dict], show_values: bool) -> list[dict[str, Any]]:
    """Per table: its size, and what is known about each column."""
    tables: dict[str, dict[str, Any]] = {}

    def table(identity: str) -> dict[str, Any]:
        return tables.setdefault(identity, {"rows": None, "bytes": None, "columns": {}})

    for namespace, blob in stored.items():
        family, _, identity = namespace.partition(":")
        if family == "io.source_stats":
            found = table(identity)
            found.update(rows=blob.get("row_count"), bytes=blob.get("byte_size"))
            for name, column in (blob.get("columns") or {}).items():
                found["columns"].setdefault(name, {}).update(column)
    learned = stored.get(STATS_NAMESPACE, {})
    for key, field in (
        (NDV_KEY, "ndv"),
        (AVG_BYTES_KEY, "avg_bytes"),
        (ROW_BYTES_KEY, "avg_bytes"),
        (QUANTILES_KEY, "quantiles"),
        (MCV_KEY, "mcv"),
    ):
        for name, value in (learned.get(key) or {}).items():
            source, _, column = name.rpartition("\x1f")
            if source.startswith("id:"):  # `obj:` is data in memory, which has no name to show
                known = table(source.removeprefix("id:"))["columns"].setdefault(column, {})
                known.setdefault(field, value)
    out = [
        {
            "name": relation_name(
                identity.partition(":")[2] or identity, identity.partition(":")[0]
            ),
            "format": identity.partition(":")[0],
            "rows": found["rows"],
            "bytes": found["bytes"],
            "columns": [_column(n, c, show_values) for n, c in sorted(found["columns"].items())],
        }
        for identity, found in tables.items()
    ]
    return sorted(out, key=lambda t: -(t["rows"] or 0))


def _column(name: str, known: dict[str, Any], show_values: bool) -> dict[str, Any]:
    out = {
        "name": name,
        "distinct": known.get("ndv"),
        "nulls": known.get("null_count"),
        "bytes": known.get("avg_bytes"),
        "range": "min" in known or "max" in known or "quantiles" in known,
        "spread": "quantiles" in known,
        "common": len(_pairs(known.get("mcv"))),
        "index": "bloom" in known,
    }
    if show_values:
        out["values"] = {key: _text(known[key])[:300] for key in _VALUES if key in known}
    return out


def _pairs(table: Any) -> Any:
    return table if isinstance(table, (dict, list)) else ()


# --- what the work costs on this machine ---------------------------------------------------------


def _speeds(hub: MetadataHub) -> list[dict[str, Any]]:
    """How fast each kind of step has run here, as rows per second of CPU time."""
    out = []
    # Copied first: a query may add to these while they are read.
    for kind, rows in list(hub.op_stats_by_kind().items()):
        rates = [
            r["n_input"] / r["cpu_ms"] * 1000.0
            for r in list(rows)
            if r.get("n_input", 0) > 0 and r.get("cpu_ms", 0) > 0
        ]
        if rates:
            out.append({"kind": kind, "seen": len(rates), "rate": median(rates)})
    return sorted(out, key=lambda s: -s["seen"])


def _costs(hub: MetadataHub, shipped: CostCoefficients) -> list[dict[str, Any]]:
    """The optimizer's price for each kind of work: as shipped, and as fitted to this machine."""
    from batcher.kyber.calibration import live_coefficients

    fitted = live_coefficients(hub)
    if fitted is None:
        return []
    return [
        {"name": f.name, "shipped": getattr(shipped, f.name), "learned": getattr(fitted, f.name)}
        for f in dataclasses.fields(shipped)
        if f.name.endswith("_row") and isinstance(getattr(shipped, f.name), float)
    ]


def _families(stored: dict[str, dict]) -> list[dict[str, Any]]:
    """Every family of entries, what it is for, and how many there are."""
    sizes: dict[str, int] = defaultdict(int)
    for namespace, entries in stored.items():
        # A table's statistics are one entry, however many fields they have.
        sizes[_family(namespace)] += 1 if ":" in namespace.partition("@")[0] else len(entries)
    return [
        {
            "name": name,
            "entries": size,
            "about": next((_ABOUT[p] for p in _PREFIXES if name.startswith(p)), ""),
        }
        for name, size in sorted(sizes.items())
    ]


_PREFIXES = sorted(_ABOUT, key=len, reverse=True)
