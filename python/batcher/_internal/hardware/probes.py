"""The one hook that clears every memoized hardware reading.

Each probe in this package is memoized, because it answers a question a running process cannot
see change — its cgroup ancestry and CPU quota, the machine's RAM, cache, and topology, the
attached accelerators — and the callers ask on every terminal op. That leaves exactly one
caller who needs them re-read: a test faking the underlying `/proc`, `/sys`, or device-node
state. This is its hook, and it lives in its own module so the package façade stays a pure
re-export list.
"""

from __future__ import annotations

from batcher._internal.accelerators import reset_accelerator_probes
from batcher._internal.hardware import (
    cache,
    cgroup,
    cpu,
    isa,
    memory,
    nvml,
    profile,
    storage,
    topology,
)
from batcher._internal.hardware.amd import reset_amd_probe
from batcher._internal.hardware.engine import detected as engine_detected
from batcher._internal.hardware.fabric.rdma import reset_fabric_probes
from batcher._internal.hardware.telemetry.dcgm import reset_dcgm_probe
from batcher._internal.hardware.telemetry.identity import reset_identity_probe

__all__ = ["reset_hardware_probes"]

# Every memoized probe in the package, by module. Listed explicitly rather than discovered by
# scanning module attributes: a scan would silently stop covering a probe the day someone
# renamed it, and the failure mode is a test that passes against a stale reading.
_MEMOIZED = (
    (
        cgroup,
        (
            "cgroup_v2_dirs",
            "cfs_quota_count",
            "_read_cgroup_v2_quota",
            # TTL-sampled rather than lifetime-memoized, but they expose the same
            # `cache_clear`, so a test faking `/sys` resets every probe through one call.
            "cgroup_throttled_ratio",
            "_cgroup_pressure_sampled",
        ),
    ),
    (cache, ("cache_hierarchy",)),
    (memory, ("machine_memory_bytes", "page_size_bytes", "hugepage_bytes", "swap_configured")),
    (isa, ("_cpuinfo_fields", "cpu_features", "cpu_vendor", "cpu_model_name", "simd_width_bits")),
    (topology, ("numa_node_count", "cpus_per_numa_node", "physical_core_count")),
    (storage, ("device_class",)),
    # The NVML handshake, not a reading: telemetry itself is deliberately never cached.
    # `host_pid` is the exception and was missing here. It is a reading — this process's PID
    # as the *host* kernel numbers it, parsed out of `/proc/self/sched` — and every per-process
    # NVML attribution is compared against it. A test faking the host PID namespace, which is
    # the whole reason the probe exists, kept reading whatever the first call returned.
    (nvml, ("_nvml", "host_pid")),
    # What the engine reported about its own CPU. Memoized for the same reason the `/sys`
    # probes are, and resettable for one more: a test that substitutes a stub engine in
    # `sys.modules` would otherwise keep reading the real one's answers. The allocator
    # readings are not listed because they are deliberately uncached — they are meant to move.
    (
        engine_detected,
        ("engine_hardware", "engine_pinning_order", "engine_numa_map"),
    ),
)


def reset_hardware_probes() -> None:
    """Forget every memoized hardware reading, so the next call re-probes the OS.

    The counterpart of `carbonite.memory.probe.reset_memory_sampling`. A name currently bound
    to a test stand-in has no cache to clear and is skipped, so patching a probe out and
    resetting in either order is safe.
    """
    for module, names in _MEMOIZED:
        for name in names:
            clear = getattr(getattr(module, name, None), "cache_clear", None)
            if clear is not None:
                clear()
    profile._reset_profile()
    # The throttling share is a delta against the counters at the start of a window, so the
    # baselines are a reading too: left in place, one test's window is differenced against the
    # next test's fake counters.
    cgroup.reset_throttle_windows()
    # `cpu.cpu_contention` samples on a 50 ms window into a module-level slot rather than an
    # `lru_cache`, so it is not in `_MEMOIZED` and was reset by nothing here. That is the same
    # kind of reading as the TTL-sampled cgroup probes listed above, and it is reset for the
    # same reason: a test that stubs `os.getloadavg` or the cgroup counters runs in well under
    # 50 ms, so without this it is answered from whatever the previous caller measured. The
    # test suite has its own teardown fixture for it (`tests/conftest._isolate_cpu_probe`),
    # which is a different point in time and does not make this hook's promise true.
    cpu.reset_cpu_probe()
    reset_accelerator_probes()
    # AMD memoizes its device *identity* (the card names present at first probe) for the same
    # reason NVML memoizes its handshake. It has always exposed `reset_amd_probe`, and this hook
    # — which promises to forget *every* memoized reading, and is what the whole test suite calls
    # — never invoked it. So an AMD test that faked `/sys/class/drm` and reset in the documented
    # way kept reading the previous answer: a test that passes while testing nothing, which is
    # the failure mode this module's explicit-list design exists to prevent and then had itself.
    reset_amd_probe()
    # The interconnect readings memoize per PCI address rather than once, so they clear
    # through their own hook instead of being listed above.
    reset_fabric_probes()
    # Device identity is the one telemetry reading that is memoized — nothing about a device's
    # compute capability or bus width changes within a process — so it needs clearing too. The
    # rest of `telemetry` is deliberately uncached: every field there is meant to move.
    reset_identity_probe()
    # DCGM memoizes a started embedded engine and a field watch, neither of which is a reading.
    # Clearing it is what lets a test substitute the bindings, and what recovers a process whose
    # engine was torn down under it.
    reset_dcgm_probe()
