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
from collections import defaultdict
from statistics import median
from typing import TYPE_CHECKING, Any

from batcher._internal.humanize.redaction import uri_without_secrets
from batcher.kyber.column_tables import (
    AVG_BYTES_KEY,
    MCV_KEY,
    NDV_KEY,
    QUANTILES_KEY,
    ROW_BYTES_KEY,
    STATS_NAMESPACE,
)

if TYPE_CHECKING:
    from batcher.config import Config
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


def learning_report(config: Config, show_values: bool = False) -> dict[str, Any]:
    """Everything learned under `config`, summarized for the Learning page.

    Args:
        config: Whose learned store to read. The active config belongs to a thread, and reading
            under another one could switch the process to a different store.
        show_values: Include statistics that are values from the data.

    Returns:
        JSON-encodable sections: ``store``, ``estimates``, ``shapes``, ``joins``, ``tables``,
        ``speeds``, ``costs`` and ``families``.
    """
    from batcher import core
    from batcher.config import config_context

    with config_context(config):
        hub = core.default_hub()
        measured = list(hub.op_stats_with_signature())
        stored = hub.learned_params()
        latest = {row["signature"]: row for row in measured}
        return {
            "store": _store(config, len(measured), stored),
            "estimates": _estimates(hub, measured),
            "shapes": _shapes(hub, stored, latest),
            "joins": _joins(hub, stored),
            "tables": _tables(stored, show_values),
            "speeds": _speeds(hub),
            "costs": _costs(hub, config),
            "families": _families(stored),
            "values_shown": show_values,
        }


def learned_entries(config: Config, family: str, show_values: bool = False) -> dict[str, Any]:
    """The raw stored entries of one family, for somebody who wants to see exactly what is kept.

    Args:
        config: Whose learned store to read.
        family: A name from the report's ``families``.
        show_values: Include values that can hold data.

    Returns:
        ``{"family", "total", "entries"}``, each entry a key and its value as text. A value that
        can hold data is None unless `show_values`.
    """
    from batcher import core
    from batcher.config import config_context

    with config_context(config):
        stored = core.default_hub().learned_params()
    found = [
        (f"{namespace.partition(':')[2]} {key}".strip(), value)
        for namespace, entries in stored.items()
        if _family(namespace) == family
        for key, value in entries.items()
    ]
    return {
        "family": family,
        "total": len(found),
        "entries": [
            {
                "key": uri_without_secrets(key.replace("\x1f", " / ")),
                "value": _text(value) if show_values or not _holds_data(family, key) else None,
            }
            for key, value in sorted(found, key=lambda e: e[0])[:_MAX_ENTRIES]
        ],
    }


def _holds_data(family: str, key: str) -> bool:
    """Whether an entry can hold values from the data. Anything not known to be safe may."""
    if family == STATS_NAMESPACE:
        return key in (QUANTILES_KEY, MCV_KEY)
    return not family.startswith(_MEASUREMENTS)


def _clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            uri_without_secrets(str(k)).replace("\x1f", " / "): _clean(v) for k, v in value.items()
        }
    if isinstance(value, list):
        return [_clean(v) for v in value]
    return uri_without_secrets(value) if isinstance(value, str) else value


def _text(value: Any) -> str:
    text = json.dumps(_clean(value), default=str)
    return text if len(text) <= _MAX_VALUE else f"{text[:_MAX_VALUE]}..."


def _family(namespace: str) -> str:
    """A namespace without the machine it was measured on, or the one table it is about."""
    return namespace.partition("@")[0].partition(":")[0]


def _store(config: Config, measured: int, stored: dict[str, dict]) -> dict[str, Any]:
    meta = config.metadata
    return {
        "backend": meta.backend,
        # Only the in-process store, and a SQLite one in memory, end with the process.
        "durable": meta.backend != "in_process" and meta.uri != ":memory:",
        "location": uri_without_secrets(meta.uri or ""),
        "measured": measured,
        "entries": sum(map(len, stored.values())),
    }


# --- how good the row estimates are --------------------------------------------------------------


def _miss(row: dict[str, Any]) -> float:
    """How far an estimate was off, as a factor of at least 1 in either direction."""
    actual, guess = max(row["n_actual"], 1), max(row["n_estimated"], 1)
    return max(actual / guess, guess / actual)


def _estimates(hub: MetadataHub, measured: list[dict[str, Any]]) -> dict[str, Any]:
    """Estimates against what was measured: overall, over time, and per operator shape."""
    from batcher.kyber.learning import measured_corrections

    judged = [r for r in measured if r.get("n_estimated", 0) > 0]
    misses = [_miss(r) for r in judged]
    size = max(_TREND_LEAST, -(-len(misses) // _TREND_POINTS))
    parts = [misses[i : i + size] for i in range(0, len(misses), size)]
    corrections = measured_corrections(hub)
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
            "correction": corrections.get(signature),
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


def _where(row: dict[str, Any] | None) -> dict[str, Any]:
    """The run and step a measurement came from, so the page can link to it."""
    return {"run": row["query_id"], "op": row["op_id"]} if row else {"run": "", "op": None}


# --- what is known about query shapes, joins and tables ------------------------------------------


def _shapes(
    hub: MetadataHub, stored: dict[str, dict], latest: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    """Per plan shape: the rows it returns, how far it shrinks its input, and its best route."""
    from batcher.kyber.learned_tuning import learned_adaptive_route

    kept = stored.get("tuning.group_reduction", {})
    routes = _by_family(stored, "tuning.adaptive_route_v1")
    out = [
        {
            "signature": key,
            "kind": (latest.get(key) or {}).get("kind", ""),
            "rows": entry["rows"],
            "seen": entry.get("n_obs", 0),
            "kept": (kept.get(key) or {}).get("ratio"),
            "routes": (arms := _arms(routes.get(key))),
            # With one route tried, the optimizer's pick is only the one it would try next.
            "best": learned_adaptive_route(hub, key) if len(arms) > 1 else None,
            **_where(latest.get(key)),
        }
        for key, entry in stored.get(STATS_NAMESPACE, {}).items()
        if isinstance(entry, dict) and "rows" in entry
    ]
    out.sort(key=lambda s: -s["seen"])
    return out[:_MAX_SHAPES]


def _joins(hub: MetadataHub, stored: dict[str, dict]) -> list[dict[str, Any]]:
    """Per join shape: what each strategy cost, and the one that is chosen now."""
    from batcher.kyber.learned_tuning import learned_join_strategy
    from batcher.metadata.outcome_context import outcome_keys

    timed = _by_family(stored, "tuning.join_arm_v3")
    out = []
    for signature in _by_family(stored, "tuning.join_cold_v1"):
        # The shape's own key, which holds every run of it whatever its size.
        arms = _arms(timed.get(outcome_keys(signature)[-1]))
        if arms:
            best = learned_join_strategy(hub, signature) if len(arms) > 1 else None
            out.append({"signature": signature, "arms": arms, "best": best})
    return out[:_MAX_SHAPES]


def _by_family(stored: dict[str, dict], family: str) -> dict[str, Any]:
    """The entries of a family, measured on whichever machine."""
    out: dict[str, Any] = {}
    for namespace, entries in stored.items():
        if _family(namespace) == family:
            out |= entries
    return out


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
            "name": uri_without_secrets(identity.partition(":")[2] or identity),
            "format": identity.partition(":")[0],
            "rows": found["rows"],
            "bytes": found["bytes"],
            "columns": [_column(n, c, show_values) for n, c in sorted(found["columns"].items())],
        }
        for identity, found in tables.items()
    ]
    return sorted(out, key=lambda t: -(t["rows"] or 0))[:_MAX_TABLES]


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
    for kind, rows in hub.op_stats_by_kind().items():
        rates = [
            r["n_input"] / r["cpu_ms"] * 1000.0
            for r in rows
            if r.get("n_input", 0) > 0 and r.get("cpu_ms", 0) > 0
        ]
        if rates:
            out.append({"kind": kind, "seen": len(rates), "rate": median(rates)})
    return sorted(out, key=lambda s: -s["seen"])


def _costs(hub: MetadataHub, config: Config) -> list[dict[str, Any]]:
    """The optimizer's price for each kind of work: as shipped, and as fitted to this machine."""
    from batcher.kyber.calibration import live_coefficients

    fitted = live_coefficients(hub)
    if fitted is None:
        return []
    shipped = config.optimizer.cost_coeffs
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
