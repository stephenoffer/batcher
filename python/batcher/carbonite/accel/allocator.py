"""The device allocator a GPU worker computes on — the pool in front of `cudaMalloc`.

`vram.py` decides *whether* an allocation may be attempted. This decides *how* the ones that
are attempted are served, and on a device the two are not the same problem. Unconfigured,
RAPIDS asks the CUDA driver for every intermediate column a query produces, and a driver
allocation is a synchronizing call: it stops the device, and it is not cheap enough to do
thousands of times. A translated chain of a dozen operators over a hundred shards does exactly
that, and the cost lands as a constant factor on every single query rather than as a visible
failure. Pointing RAPIDS at a suballocated pool is the largest single-line lever this package
has on GPU throughput, and it is off until asked for because it reserves memory a co-tenant on
the same device can then no longer see.

Three concerns, deliberately separated so only the last one needs a GPU:

* `plan_allocator` is arithmetic over a config and a device's reservable bytes. It is pure,
  which is why the sizing is tested rather than assumed.
* `configure_device_memory` applies a plan to this process, once, and reports whether it
  applied. It degrades in one direction only: a build with no RMM, an allocator RMM does not
  offer, or a device that refuses the reservation each leave the worker on the allocator it
  already had, because a GPU worker that computes slowly is worth more than one that will not
  start.
* `device_allocator_state` reads back what is configured and, when statistics were asked for,
  the device high-water mark — the figure `core.energy`'s stage meter reports as *measured*
  rather than declared.

The size the pool is asked for is `VramPool.usable_bytes`, not the device's capacity. That is
the whole point of routing it through Carbonite: the headroom the pool already holds back for
the CUDA context, fragmentation, and a co-tenant is the headroom the allocator must respect
too, and two different answers to "how much of this device is mine" is how a fleet ends up
with an allocator that succeeds and a stage that then cannot fit its model.
"""

from __future__ import annotations

import contextlib
import importlib
import threading
from dataclasses import dataclass

from batcher._internal.logging import note_suppressed
from batcher._internal.optional import loaded
from batcher.carbonite.accel.device.rmm_adopt import adopt_rmm_everywhere, install_rmm_resource

__all__ = [
    "AllocatorPlan",
    "configure_device_memory",
    "device_allocator_state",
    "plan_allocator",
    "prepare_device_memory",
    "reset_device_allocator",
]

#: Smallest pool worth reserving. Below this the reservation costs more in lost headroom than
#: it saves in driver calls, so the plan degrades to the driver allocator rather than carving
#: a pool out of a device that has nothing left to give.
MIN_POOL_BYTES = 64 << 20

#: RMM rounds a pool to the device's allocation granularity, so an initial size is aligned
#: down to a multiple of this rather than handed over as an arbitrary byte count.
_ALIGN = 256 << 20

_lock = threading.Lock()
_applied: AllocatorPlan | None = None
_statistics_adaptor = None
#: `prepare_device_memory`'s own settled answer, per `tenants` value it has been asked for.
#: Distinct from `_applied`, which records only a plan that was successfully *installed*: a
#: worker where RMM is absent or the device refused the reservation never sets `_applied`, so
#: keying the early return on it re-priced the device on every single shard — three NVML round
#: trips, measured at 414 ms — for a plan that had already been decided and could not change.
_prepared: dict[int, bool] = {}


@dataclass(frozen=True, slots=True)
class AllocatorPlan:
    """What a GPU worker should point RAPIDS at, sized for one device.

    Attributes:
        allocator: `default`, `pool`, `async`, or `managed`. `default` means make no change.
        initial_bytes: Bytes reserved when the pool is created.
        maximum_bytes: Ceiling the pool may grow to, `0` for unbounded.
        spill_to_host: Let cuDF move columns to host memory instead of failing.
        statistics: Track allocation counts and the device high-water mark.
    """

    allocator: str = "default"
    initial_bytes: int = 0
    maximum_bytes: int = 0
    spill_to_host: bool = False
    statistics: bool = False

    @property
    def is_inert(self) -> bool:
        """Whether applying this plan would change nothing about the worker."""
        return self.allocator == "default" and not self.spill_to_host and not self.statistics


def plan_allocator(cfg, usable_bytes: int) -> AllocatorPlan:
    """Size a device allocator from the accelerator config and a device's reservable bytes.

    `usable_bytes` is what `VramPool.usable_bytes` reports: capacity less the VRAM headroom
    and less whatever another process already holds. Sizing from it rather than from capacity
    is what keeps the allocator and the admission check agreeing about the same device.

    A device whose reservable bytes are unknown (`0`, the answer on a host with no NVML and
    the honest answer on a device already full) plans no pool at all. Reserving a pool from a
    figure nobody measured is how a worker takes memory a co-tenant was using.

    Args:
        cfg: The `DeviceMemoryConfig` section to plan from.
        usable_bytes: Bytes of one device this worker may reserve.

    Returns:
        The plan to apply, inert when the config asks for nothing or the device cannot say
        how much it has.

    Examples:
        .. doctest::

            >>> from batcher.config import DeviceMemoryConfig
            >>> from batcher.carbonite.accel import plan_allocator
            >>> bare = DeviceMemoryConfig(allocator="default", statistics=False)
            >>> plan_allocator(bare, 40 << 30).is_inert
            True
            >>> pooled = DeviceMemoryConfig(allocator="pool")
            >>> plan_allocator(pooled, 40 << 30).initial_bytes >> 30
            20
    """
    tail = AllocatorPlan(spill_to_host=bool(cfg.spill_to_host), statistics=bool(cfg.statistics))
    if cfg.allocator == "default":
        return tail
    maximum = _align(int(usable_bytes * min(1.0, max(0.0, cfg.pool_max_fraction))))
    initial = _align(int(usable_bytes * min(1.0, max(0.0, cfg.pool_initial_fraction))))
    if maximum < MIN_POOL_BYTES:
        # Nothing worth pooling: no measurement, or a device a co-tenant has already filled.
        return tail
    return AllocatorPlan(
        allocator=cfg.allocator,
        initial_bytes=max(MIN_POOL_BYTES, min(initial, maximum)),
        maximum_bytes=maximum,
        spill_to_host=tail.spill_to_host,
        statistics=tail.statistics,
    )


def _align(nbytes: int) -> int:
    """`nbytes` rounded down to the allocation granularity RMM reserves in."""
    return max(0, nbytes) // _ALIGN * _ALIGN


def configure_device_memory(plan: AllocatorPlan) -> bool:
    """Point this process's RAPIDS allocator at `plan`, once per process.

    Idempotent by design: every GPU task body calls it, and a Ray worker runs many. Re-applying
    a pool would free the first one out from under the columns living in it, so the second call
    onwards is a no-op that reports the first call's answer.

    Args:
        plan: The allocator plan to apply, from `plan_allocator`.

    Returns:
        True when this process is now running on the planned allocator; False when the plan
        was inert, RMM is absent, or the device refused the reservation — in every one of
        which the worker keeps the allocator it already had and still computes correct results.
    """
    global _applied
    if plan.is_inert:
        return False
    with _lock:
        if _applied is not None:
            return _applied.allocator == plan.allocator
        applied = False
        if plan.allocator != "default" or plan.statistics:
            applied = _apply_resource(plan)
        if _apply_spill(plan):
            applied = True
        if applied:
            _applied = plan
        return applied


def _apply_resource(plan: AllocatorPlan) -> bool:
    """Install the planned RMM device resource, reporting whether it took."""
    global _statistics_adaptor
    try:
        import rmm
    except Exception as exc:  # pragma: no cover - exercised only where RAPIDS is installed
        note_suppressed("carbonite", "install a device allocator", exc)
        return False
    try:
        resource = _device_resource(rmm, plan)
        if plan.statistics:
            adaptor = getattr(rmm.mr, "StatisticsResourceAdaptor", None)
            if adaptor is not None:
                resource = adaptor(resource)
                _statistics_adaptor = resource
        install_rmm_resource(rmm, resource)
    except Exception as exc:  # a device-side refusal
        note_suppressed("carbonite", f"install a {plan.allocator} device allocator", exc)
        _statistics_adaptor = None
        return False
    # cuDF is not the only library allocating out of this device: CuPy and Numba each ship their
    # own allocator, and a second pool on one board is what turns a healthy reservation into an
    # out-of-memory nobody can account for. See `device.rmm_adopt`.
    adopt_rmm_everywhere()
    return True


def _device_resource(rmm, plan: AllocatorPlan):
    """The RMM device resource `plan` asks for.

    `default` returns the process's current resource unchanged, so asking for statistics alone
    measures the allocator the worker already had rather than quietly replacing it. An RMM
    with no stream-ordered pool falls back to a suballocated one, which is the same shape of
    win through a different mechanism.
    """
    mr = rmm.mr
    if plan.allocator == "default":
        return mr.get_current_device_resource()
    if plan.allocator == "async":
        async_mr = getattr(mr, "CudaAsyncMemoryResource", None)
        if async_mr is not None:
            return async_mr(initial_pool_size=plan.initial_bytes)
        note_suppressed(
            "carbonite",
            "use a stream-ordered device pool",
            RuntimeError("this RMM has no CudaAsyncMemoryResource"),
        )
    base = mr.ManagedMemoryResource() if plan.allocator == "managed" else mr.CudaMemoryResource()
    return mr.PoolMemoryResource(
        base, initial_pool_size=plan.initial_bytes, maximum_pool_size=plan.maximum_bytes or None
    )


def _apply_spill(plan: AllocatorPlan) -> bool:
    """Turn on cuDF's host spilling when the plan asks for it."""
    if not plan.spill_to_host:
        return False
    try:
        import cudf

        cudf.set_option("spill", True)
    except Exception as exc:  # pragma: no cover - exercised only with cuDF installed
        note_suppressed("carbonite", "enable device-to-host spilling", exc)
        return False
    return True


def device_allocator_state() -> dict:
    """What this process's device allocator is, and what it has peaked at.

    Returns:
        `allocator` (the applied strategy, `default` when none was), `pool_bytes` (the
        ceiling it was sized to), and `peak_bytes` (the device high-water mark, `0` when
        statistics were not requested — never a guess).

    Examples:
        .. doctest::

            >>> from batcher.carbonite.accel import device_allocator_state
            >>> device_allocator_state()["allocator"]
            'default'
    """
    applied = _applied
    return {
        "allocator": applied.allocator if applied else "default",
        "pool_bytes": applied.maximum_bytes if applied else 0,
        "peak_bytes": _peak_bytes(),
    }


def _peak_bytes() -> int:
    """Device high-water bytes from the statistics adaptor, or `0` when it is not tracking."""
    adaptor = _statistics_adaptor
    if adaptor is None:
        return 0
    try:
        counts = adaptor.allocation_counts
        peak = getattr(counts, "peak_bytes", None)
        return int(peak if peak is not None else counts["peak_bytes"])
    except Exception as exc:  # pragma: no cover - adaptor shape differs across RMM versions
        note_suppressed("carbonite", "read the device high-water mark", exc)
        return 0


def prepare_device_memory(*, tenants: int = 1) -> bool:
    """Configure this worker's device allocators from the active config and its own device.

    The one call a GPU task body makes. It measures the device this process can actually see
    rather than taking the driver's word for the fleet, sizes the pool through a `VramPool` so
    the headroom matches what admission already reserved, and applies the plan once.

    Configures **both** allocators a GPU worker can end up allocating through, because a
    process routinely uses both and they fail differently: RAPIDS/RMM for the relational
    kernels, and PyTorch's caching allocator for anything running a model. Only the first was
    configured, so an inference stage — the workload that spends the most of a device — got
    none of this and kept PyTorch's fragmentation-prone defaults.

    Args:
        tenants: Processes packed onto this worker's device (the fractional `num_gpus`
            denominator). It divides **both** per-process budgets, so four actors sharing a
            board are each capped at roughly a quarter of it rather than each believing they
            may address the whole thing. It reached only the PyTorch cap before, which left the
            RMM pool — the allocator the relational fan-out actually runs on — sized for the
            whole device in every co-tenant. Four tasks at the default
            `pool_initial_fraction` of 0.5 then reserved 200% of the board between them, and
            the fan-out is deliberately built to pack: `gpu_shard_oversubscribe` cuts four
            times as many shards as there are devices precisely so several share one. The
            arithmetic is only ever exercised at a tenancy above one, which is why a
            single-device host never reproduced it.

    Returns:
        True when this process is now running on at least one configured allocator.

    Examples:
        .. doctest::

            >>> from batcher.carbonite.accel import prepare_device_memory
            >>> prepare_device_memory()  # no device on this host, so nothing to configure
            False
    """
    from batcher.carbonite.accel.device import configure_torch_allocator, plan_torch_allocator
    from batcher.config import active_config

    # Already decided: say so without re-measuring. `configure_device_memory` is idempotent and
    # returns early, but only *after* this function has priced the device — a call into NVML for
    # the inventory, one for the live telemetry, and one for this process's own share. Measured
    # on a T4 worker serving shard after shard, that is **414 ms every shard**, spent re-deriving
    # a pool that was built once and cannot be rebuilt. It went unnoticed while Ray tore the
    # worker down between tasks and the answer genuinely was different each time; with
    # `max_calls=0` it became the largest per-shard cost left.
    #
    # Keyed on `tenants`, because that is the one input that legitimately differs between two
    # calls in one worker — a stage packed four to a device asks for a different PyTorch cap
    # than one that had the device to itself — and memoizing across it would silently hand the
    # second stage the first stage's cap.
    key = max(1, int(tenants))
    settled = _prepared.get(key)
    if settled is not None:
        return settled

    cfg = active_config().accelerator
    plan = plan_allocator(cfg.memory, visible_device_usable_bytes(cfg.vram_headroom, key))
    applied = configure_device_memory(plan)
    # Deliberately not short-circuited: an RMM plan that was inert (the default) must not stop
    # the PyTorch allocator from being configured, since the two govern different callers.
    result = configure_torch_allocator(plan_torch_allocator(cfg, tenants=key)) or applied
    _prepared[key] = result
    return result


def visible_device_usable_bytes(headroom: float, tenants: int = 1) -> int:
    """Reservable bytes on the device this process is bound to, or `0` when it cannot tell.

    Reads capacity from the local inventory and subtracts what is already resident, so a
    worker sharing a device with another tenant plans a pool out of the remainder rather than
    out of a device it does not have to itself.

    Args:
        headroom: Fraction of the device held back for the CUDA context and fragmentation.
        tenants: Processes packed onto this device by the scheduler. Folded into the pool's
            declared `share`, which is exactly the case that attribute exists for: co-tenants
            that start *together* each measure an empty device, because measurement can only
            see a neighbour that has already allocated, and the neighbour has not yet.
    """
    from batcher._internal.accelerators import gpu_inventory
    from batcher._internal.hardware.devices import current_physical_index
    from batcher._internal.hardware.nvml import device_telemetry, own_device_memory
    from batcher.carbonite.accel.vram import VramPool

    devices = gpu_inventory()
    if not devices:
        # NVML is not a RAPIDS dependency and is easy to leave out of a worker image, and
        # without it the whole inventory is empty — so **every** device-memory decision this
        # engine makes silently sizes against nothing: no RMM pool is built, the frame cache's
        # budget is zero, and an overflowing shard is subdivided blind rather than measured.
        # Measured on a six-T4 fleet, all four at once, on workers that had CUDA and cuDF and
        # simply no `pynvml`.
        #
        # The CUDA runtime knows the same two numbers and is present wherever the device is, so
        # it answers when NVML cannot. It reports free-and-total for the *bound* device, which
        # is the pair this function is built out of.
        return _runtime_usable_bytes(headroom, tenants)
    # Under MPS this process shares one device with its co-tenants, and they all start at
    # once against an empty device: without a declared share each would plan for the whole of
    # it and they would fail together. `mps_client_share` is `1.0` off MPS and wherever the
    # tenancy is unpublished, which is the sizing this pool has always done.
    from batcher.carbonite.accel.affinity import mps_client_share

    # The device this worker is *bound to*, not physical 0. Sizing a pool from device 0's
    # capacity and device 0's residency, then reserving it on device 3, is wrong in both terms
    # at once: the wrong capacity on a mixed node, and a co-tenant's footprint read off a board
    # nobody involved is using. It was invisible on a one-GPU host and wrong on every node the
    # engine is meant to run on.
    bound = current_physical_index()
    telemetry = {t.index: t for t in device_telemetry()}
    index = bound if bound is not None and bound in telemetry else 0
    capacity = telemetry[index].memory_total_bytes if index in telemetry else 0
    if not capacity:  # no live telemetry — fall back to the static inventory's first device
        capacity = int(devices[0].get("memory_bytes", 0) or 0)
    # The smaller of the two shares, not their product. They are usually two readings of the
    # *same* processes — Ray packs four tasks onto a board, and those four tasks are the four
    # MPS clients — so multiplying would divide the device by sixteen for four tenants. That is
    # safe against an out-of-memory and expensive in the other direction: past a certain point
    # the planned pool falls under `MIN_POOL_BYTES`, no pool is built at all, and the worker
    # spends the query on the driver allocator that is 3.25x slower. Taking the minimum honors
    # whichever signal reports the device as more crowded without assuming the two count
    # disjoint sets, which nothing here can establish.
    share = min(mps_client_share(), 1.0 / max(1, int(tenants)))
    pool = VramPool(capacity_bytes=capacity, headroom=headroom, share=share)
    if not pool.capacity_bytes:
        return 0
    if index in telemetry:
        # Measured rather than accounted where the driver will attribute it: what this
        # process holds is not what this pool admitted, and on a shared device the
        # difference is charged to the co-tenant.
        pool.observe_external(
            0,
            int(telemetry[index].memory_used_bytes),
            own_bytes=own_device_memory(index),
        )
    return pool.usable_bytes(0)


def reset_device_allocator() -> None:
    """Forget the applied plan so the next `configure_device_memory` acts again.

    For tests and for a worker deliberately re-pointed between stages. It does not free the
    pool: RMM owns that, and freeing it under live columns is a use-after-free.
    """
    global _applied, _statistics_adaptor
    with _lock:
        _applied = None
        _statistics_adaptor = None
        _prepared.clear()


def _runtime_usable_bytes(headroom: float, tenants: int = 1) -> int:
    """`visible_device_usable_bytes` from the CUDA runtime, for a host with no NVML.

    `cudaMemGetInfo` is the runtime's own free-and-total for the device this thread is bound to
    — the same device `CUDA_VISIBLE_DEVICES` gave the process — so it needs neither an index nor
    a telemetry table. Free rather than total is what makes it equivalent to the NVML path: a
    co-tenant's resident bytes are already subtracted by the driver.

    Tried through whichever CUDA binding the process happens to have. A GPU worker in this
    engine has at least one of them by construction — cuDF pulls in RMM and CuPy, and an
    inference worker has torch — and a process with none has no device either.

    Returns:
        Reservable bytes, or `0` when no binding can answer, which every caller reads as
        "unknown" and treats exactly as it treated an empty inventory.
    """
    from batcher.carbonite.accel.affinity import mps_client_share
    from batcher.carbonite.accel.vram import VramPool

    free, total = _runtime_mem_info()
    if not total:
        return 0
    share = min(mps_client_share(), 1.0 / max(1, int(tenants)))
    pool = VramPool(capacity_bytes=int(total), headroom=headroom, share=share)
    if not pool.capacity_bytes:
        return 0
    # `total - free` is what everything on the board holds, this process included. That is the
    # same quantity the NVML path reads as `memory_used_bytes`, and it is passed the same way.
    pool.observe_external(0, int(total) - int(free), own_bytes=0)
    return pool.usable_bytes(0)


def _runtime_mem_info() -> tuple[int, int]:
    """`(free, total)` device bytes from any available CUDA binding, or `(0, 0)`.

    Ordered by how likely the binding is to already be imported in the process asking, so the
    common case costs an attribute lookup rather than an import.
    """
    import sys

    if (cupy := sys.modules.get("cupy")) is not None:
        with contextlib.suppress(Exception):
            return tuple(cupy.cuda.runtime.memGetInfo())
    if (torch := loaded("torch")) is not None:
        with contextlib.suppress(Exception):
            return tuple(torch.cuda.mem_get_info())
    for name, read in (
        ("cupy", lambda m: m.cuda.runtime.memGetInfo()),
        ("torch", lambda m: m.cuda.mem_get_info()),
    ):
        with contextlib.suppress(Exception):
            return tuple(read(importlib.import_module(name)))
    return (0, 0)
