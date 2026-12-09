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


def relaxed_swap_limit(baseline_swap):
    """Execution ceiling from the measured pre-launch baseline, capped at 4620 MiB."""
    return min(RELAXED_DARWIN["swap_limit_cap"],
               max(2900, float(baseline_swap) + 300))


def relaxed_profile(baseline_swap=None):
    gate = dict(RELAXED_DARWIN)
    gate["dynamic_swap_limit"] = True
    gate["swap_limit"] = relaxed_swap_limit(baseline_swap) \
        if baseline_swap is not None else None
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
    relaxed = relaxed_profile()
    # The relaxed ceiling is derived from the measured pre-launch baseline,
    # never from the configured admission maximum. The monitor re-derives it
    # from its own baseline and records the value it enforced.
    relaxed["admission_swap"] = RELAXED_DARWIN["admission_swap"]
    observation = stable_pre_admission(host, pressure, relaxed)
    if not observation["ok"]:
        return None, {"selected": None, "reason": "relaxed pre-admission controls failed",
                      "host": values, "pre_admission": observation}
    baseline_swap = observation["samples"][-1]["swap"]
    relaxed["swap_limit"] = relaxed_swap_limit(baseline_swap)
    return relaxed, {"selected": relaxed["name"],
                     "reason": "strict failed; relaxed observation and policy controls passed",
                     "host": values, "pre_admission": observation,
                     "baseline_swap_mib": baseline_swap,
                     "execution_swap_limit_mib": relaxed["swap_limit"],
                     "swap_limit_basis": "measured pre-launch baseline"}


def evaluate_execution(values, baseline, gate, pressure_state="unknown", warn_since=None,
                       now=None, pressure_events=(), pressure_available=None,
                       critical_seen=False):
    """Authoritative execution policy evaluation, shared by controls and monitor."""
    now = time.monotonic_ns() if now is None else now
    state = pressure_state
    saw_warn_event = False
    for event in pressure_events:
        event_state = event.get("state")
        if event_state == "critical":
            critical_seen = True
        elif event_state == "warn":
            saw_warn_event = True
            if warn_since is None:
                warn_since = int(event.get("monotonic_ns", now))
        elif event_state == "normal":
            warn_since = None
        elif event_state in ("unknown", None):
            state = "unknown"
    if not saw_warn_event and state == "normal":
        warn_since = None
    limit = gate.get("swap_limit")
    if gate.get("dynamic_swap_limit") and baseline.get("swap") is not None:
        limit = relaxed_swap_limit(baseline["swap"])
    reason = None
    if values.get("free") is None or values.get("swap") is None or baseline.get("swap") is None:
        reason = "missing safety readings"
    elif values["free"] < gate.get("execution_free", 20):
        reason = f"free<{gate.get('execution_free', 20)}% ({values['free']}%)"
    elif "swap_growth" in gate and values["swap"] - baseline["swap"] > gate["swap_growth"]:
        reason = f"swap increase>{gate['swap_growth']}MiB"
    elif limit is not None and values["swap"] > limit:
        reason = f"absolute swap>{limit}MiB ({values['swap']})"
    elif gate.get("require_pressure_normal"):
        if pressure_available is False or state not in ("normal", "warn", "critical"):
            reason = "native pressure unavailable or unknown"
        elif critical_seen or state == "critical":
            reason = "native memory pressure critical"
        elif state == "warn":
            if warn_since is None:
                warn_since = now
            elif now - warn_since >= gate["warn_sustained_ns"]:
                reason = "sustained native memory pressure warn"
    return {"reason": reason, "warn_since": warn_since,
            "critical_seen": critical_seen, "swap_limit": limit,
            "pressure_state": state}


def execution_stop(values, baseline, gate, pressure_state="unknown", warn_since=None, now=None):
    """Compatibility wrapper over the authoritative evaluator."""
    verdict = evaluate_execution(values, baseline, gate, pressure_state, warn_since, now)
    return verdict["reason"], verdict["warn_since"]
