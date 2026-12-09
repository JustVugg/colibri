#!/usr/bin/env python3
"""Scoped resource profiles for the C30e E1 Darwin qualification supervisor.

The original strict profiles are unchanged and are always preferred when they
pass. The separately identified relaxed Darwin profile is an internal
experimental policy for the current qualification host only; its numbers are
not Apple-certified limits and are never applied to another platform or to
generic inference, server, planner or build paths.
"""
import time
from contextlib import contextmanager


@contextmanager
def pressure_observation():
    """Provide a validated native observer or an explicit unavailable marker."""
    from c30e_e1_memory import DarwinMemoryPressure, UnavailablePressure
    try:
        pressure = DarwinMemoryPressure()
    except OSError as exc:
        pressure = UnavailablePressure(str(exc))
    try:
        yield pressure
    finally:
        pressure.close()

# Historical strict identities. Neither value is altered by the relaxed policy.
STRICT_FIXTURE = {"name": "strict-fixture", "admission_free": 40,
                  "admission_swap": 3400, "execution_free": 20, "stop_free": 20,
                  "swap_growth": 256, "timeout": 30}
STRICT_TARGET = {"name": "strict-target", "admission_free": 40,
                 "admission_swap": 2600, "execution_free": 20, "stop_free": 20,
                 "swap_limit": 2900, "timeout": 120}

RELAXED_DARWIN = {
    "name": "relaxed-darwin-experimental-20261209",
    "scope": "current qualification host only; not a global or Apple-certified limit",
    "admission_free": 30,
    "admission_swap": 4320,
    "execution_free": 20,
    "swap_limit_cap": 4620,
    "swap_growth": 300,
    "timeout": 120,
    "require_pressure_normal": True,
    "pre_admission_samples": 3,
    "pre_admission_interval_s": 0.5,
    "stable_swap_delta_mib": 32,
    "warn_sustained_ns": 5_000_000_000,  # bounded documented duration: 5 s
}
# Keep legacy key names used by the runner's pure helpers.
FIXTURE_GATE = STRICT_FIXTURE
TARGET_GATE = STRICT_TARGET


def relaxed_swap_limit(admission_swap):
    """max(2900, admission_swap + 300), capped at 4620 MiB."""
    return min(RELAXED_DARWIN["swap_limit_cap"],
               max(2900, float(admission_swap) + 300))


def relaxed_profile(admission_swap=None):
    gate = dict(RELAXED_DARWIN)
    gate["swap_limit"] = relaxed_swap_limit(
        RELAXED_DARWIN["admission_swap"] if admission_swap is None else admission_swap)
    return gate


def strict_profile(kind):
    if kind not in ("fixture", "target"):
        raise ValueError("unknown supervisor kind")
    return dict(STRICT_FIXTURE if kind == "fixture" else STRICT_TARGET)


def admission_pass(values, gate, stale, pressure_state=None):
    """Pure admission decision; missing or unavailable inputs never relax."""
    if stale or not isinstance(values, dict):
        return False
    free, swap = values.get("free"), values.get("swap")
    if free is None or swap is None:
        return False
    if free < gate["admission_free"] or swap > gate["admission_swap"]:
        return False
    return not gate.get("require_pressure_normal") or pressure_state == "normal"


def stable_pre_admission(host, pressure=None, gate=None):
    """Bounded, explicit pre-admission sampling of host and native pressure."""
    gate = gate or relaxed_profile()
    count, interval = gate["pre_admission_samples"], gate["pre_admission_interval_s"]
    readings, states = [], []
    for index in range(count):
        if index:
            time.sleep(interval)
        readings.append(host())
        states.append(pressure.state if pressure is not None and pressure.available else None)
    swaps = [value.get("swap") for value in readings]
    frees = [value.get("free") for value in readings]
    valid = all(swap is not None for swap in swaps) and all(free is not None for free in frees)
    stable = valid and max(swaps) - min(swaps) <= gate["stable_swap_delta_mib"]
    pressure_ok = not gate.get("require_pressure_normal") or all(
        state == "normal" for state in states)
    ok = stable and pressure_ok and all(
        free >= gate["admission_free"] and swap <= gate["admission_swap"]
        for free, swap in zip(frees, swaps))
    return {"ok": ok, "samples": readings, "pressure_states": states,
            "swap_delta_mib": max(swaps) - min(swaps) if valid else None,
            "stable": stable, "pressure_ok": pressure_ok,
            "sample_count": count, "interval_s": interval}


def select(kind, host, pressure=None):
    """Prefer strict; use relaxed only after its observation controls pass.

    Returns (gate, decision). A refused decision has gate=None and never
    relaxes a threshold in response to a failed arm.
    """
    strict = strict_profile(kind)
    values = host()
    if admission_pass(values, strict, []):
        return strict, {"selected": strict["name"], "reason": "strict admission passed",
                        "host": values, "pre_admission": None}
    state = pressure.state if pressure is not None and pressure.available else None
    if state != "normal":
        return None, {"selected": None,
                      "reason": "relaxed admission requires NORMAL native pressure; "
                                f"observed {state!r}", "host": values, "pre_admission": None}
    relaxed = relaxed_profile(strict["admission_swap"])
    # The relaxed limit is host-specific and may exceed the strict one; rebind
    # its admission swap to the explicit relaxed value, never to strict.
    relaxed["admission_swap"] = RELAXED_DARWIN["admission_swap"]
    relaxed["swap_limit"] = relaxed_swap_limit(relaxed["admission_swap"])
    observation = stable_pre_admission(host, pressure, relaxed)
    if not observation["ok"]:
        return None, {"selected": None, "reason": "relaxed pre-admission controls failed",
                      "host": values, "pre_admission": observation}
    return relaxed, {"selected": relaxed["name"],
                     "reason": "strict failed; relaxed observation and policy controls passed",
                     "host": values, "pre_admission": observation}


def execution_stop(values, baseline, gate, pressure_state="unknown", warn_since=None, now=None):
    """Pure execution-stop decision mirroring the monitored thresholds."""
    if values.get("free") is None or values.get("swap") is None or baseline.get("swap") is None:
        return "missing safety readings", warn_since
    if values["free"] < gate.get("execution_free", 20):
        return f"free<{gate.get('execution_free', 20)}% ({values['free']}%)", warn_since
    if "swap_growth" in gate and values["swap"] - baseline["swap"] > gate["swap_growth"]:
        return f"swap increase>{gate['swap_growth']}MiB", warn_since
    if "swap_limit" in gate and values["swap"] > gate["swap_limit"]:
        return f"absolute swap>{gate['swap_limit']}MiB ({values['swap']})", warn_since
    if gate.get("require_pressure_normal"):
        if pressure_state == "critical":
            return "native memory pressure critical", warn_since
        if pressure_state == "warn":
            at = now if now is not None else time.monotonic_ns()
            if warn_since is None:
                return None, at
            if at - warn_since >= gate["warn_sustained_ns"]:
                return "sustained native memory pressure warn", warn_since
            return None, warn_since
    return None, None
