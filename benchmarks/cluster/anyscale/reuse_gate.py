"""Print the common-subplan reuse gate's inputs for every query of a suite, executing none.

Reuse is decided by comparing a repeated subtree's estimated cost with the whole optimized
plan's (`kyber/common_subplan.py`). This prints that comparison for each candidate the gate
prices, so a change to the bar can be checked against every query on the scale it will run
at, without timing anything. Each query is planned up to the reuse verdict and then stopped.

Run it as a job step (see `submit.py`):

    sh python benchmarks/cluster/anyscale/reuse_gate.py --benchmark tpcds --scale 10
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import batcher as bt
import batcher.api.subplan_reuse as reuse
import batcher.kyber.common_subplan as gate
from sources import tables as src

_SUITES = {"tpch": "suites.standard.tpch", "tpcds": "suites.standard.tpcds"}


class _Stop(BaseException):
    """Raised past the reuse step's own `except Exception`, so nothing executes."""


def _instrument() -> None:
    """Print every candidate the gate prices, and stop each query once reuse has decided."""
    worth = gate._worth_materializing

    def spy(node, priced, appearances, **kwargs):
        verdict = worth(node, priced, appearances, **kwargs)
        one, total = priced.model.cost(node).total(), priced.total()
        share = one * appearances / total if total > 0 else float("nan")
        print(
            f"  GATE {type(node).__name__} appearances={appearances} one={one:.3e} "
            f"total={total:.3e} share={share:.3f} keys_only={kwargs.get('keys_only')} -> {verdict}",
            flush=True,
        )
        return verdict

    def stop(*_args, **_kwargs):
        raise _Stop("materialize")

    decide = reuse._reuse

    def decided(*args, **kwargs):
        decide(*args, **kwargs)
        raise _Stop("nothing to materialize")

    gate._worth_materializing = spy
    reuse._materialize = stop
    reuse._reuse = decided


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--benchmark", choices=sorted(_SUITES), required=True)
    p.add_argument("--scale", type=float, default=1.0)
    args = p.parse_args()

    queries = importlib.import_module(_SUITES[args.benchmark]).QUERIES
    sess = bt.Session()
    for name, table in src.load_tables(args.benchmark, args.scale).items():
        sess.register(name, bt.from_arrow(table))
    _instrument()
    for name, sql in queries.items():
        print(name, flush=True)
        try:
            sess.sql(sql).to_arrow()
        except _Stop as stop:
            print(f"  stop: {stop}", flush=True)
        except Exception as exc:
            print(f"  error: {type(exc).__name__}: {exc}", flush=True)
        else:
            print("  (executed: reuse was not consulted)", flush=True)


if __name__ == "__main__":
    main()
