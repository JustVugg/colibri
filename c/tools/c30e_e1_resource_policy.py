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

# Two independent native mechanisms are retained. The libdispatch observer
# delivers timestamped transitions; the host sampler reads the same kernel
# pressure level by sysctl on every sample. Neither mechanism supersedes the
# other: the conservative union of both decides every mandatory observation.
PRESSURE_LEVEL_STATE = {1: "normal", 2: "warn", 4: "critical"}
PRESSURE_SEVERITY = {"normal": 0, "warn": 1, "critical": 2}


def pressure_state_from_level(level):
    """Map a sampled native pressure level; unknown levels never imply NORMAL."""
    return PRESSURE_LEVEL_STATE.get(level)


def combined_pressure_state(values, observed_state):
    """Conservative union of the sampled sysctl level and dispatch state.

    Both mechanisms are mandatory for the relaxed policy. Missing or unknown
    observations cannot be converted into NORMAL.
    """
    if not isinstance(values, dict):
        values = {}
    sampled = pressure_state_from_level(values.get("pressure_level"))
    if sampled is None:
        return "unknown"
    if observed_state not in PRESSURE_SEVERITY:
        return "unknown"
    states = [state for state in (sampled, observed_state)
              if state in PRESSURE_SEVERITY]
    return max(states, key=lambda s: PRESSURE_SEVERITY[s]) if states else "unknown"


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
    state = combined_pressure_state(values, pressure_state)
    return not gate.get("require_pressure_normal") or state == "normal"


def stable_pre_admission(host, pressure=None, gate=None):
    """Bounded, explicit pre-admission sampling of host and native pressure."""
    gate = gate or relaxed_profile()
    count, interval = gate["pre_admission_samples"], gate["pre_admission_interval_s"]
    readings, states = [], []
    for index in range(count):
        if index:
            time.sleep(interval)
        reading = host()
        readings.append(reading)
        observed = pressure.state if pressure is not None and pressure.available else "unknown"
        states.append(combined_pressure_state(reading, observed))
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
    observed = pressure.state if pressure is not None and pressure.available else "unknown"
    state = combined_pressure_state(values, observed)
    if state != "normal":
        return None, {"selected": None,
                      "reason": "relaxed admission requires NORMAL native pressure; "
                                f"observed {state!r}", "host": values,
                      "dispatch_state": observed, "combined_state": state,
                      "pre_admission": None}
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
                       critical_seen=False, max_warn_ns=0):
    """Authoritative execution policy evaluation, shared by controls and monitor.

    Dispatch transitions and the per-sample sysctl level are both mandatory
    native observations. Events are replayed in timestamp order so a CRITICAL
    is latched and a WARN interval that starts or ends between samples keeps
    its real duration. Completed intervals stay latched in ``max_warn_ns``.
    """
    now = time.monotonic_ns() if now is None else now
    events = list(pressure_events or ())
    if isinstance(values, dict) and "pressure_level" in values:
        sampled = pressure_state_from_level(values.get("pressure_level"))
        events.append({"state": sampled or "unknown", "monotonic_ns": now,
                       "source": "sampled_sysctl"})
    # Replay the retained history from its beginning. Each mechanism owns its
    # own state: NORMAL from one cannot clear WARN from the other.
    sources = {"dispatch": "normal" if events else pressure_state,
               "sampled_sysctl": "normal"}
    if events:
        warn_since = None
    critical_seen = bool(critical_seen)
    max_warn_ns = int(max_warn_ns or 0)
    unknown_seen = False
    state = pressure_state
    for event in sorted(events, key=lambda e: e.get("monotonic_ns", now)):
        event_state = event.get("state")
        at_ns = int(event.get("monotonic_ns", now))
        source = event.get("source", "dispatch")
        sources[source] = event_state
        unknown_seen |= event_state not in PRESSURE_SEVERITY
        critical_seen |= event_state == "critical"
        state = max((s for s in sources.values() if s in PRESSURE_SEVERITY),
                    key=PRESSURE_SEVERITY.get, default="unknown")
        if state == "warn":
            if warn_since is None:
                warn_since = at_ns
        else:
            if warn_since is not None:
                max_warn_ns = max(max_warn_ns, at_ns - warn_since)
            warn_since = None
    state = combined_pressure_state(values, pressure_state)
    if not events and state == "normal":
        warn_since = None
    if state == "warn" and warn_since is None:
        warn_since = now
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
        if pressure_available is not True or unknown_seen or state not in PRESSURE_SEVERITY:
            reason = "native pressure unavailable or unknown"
        elif critical_seen or state == "critical":
            reason = "native memory pressure critical"
        elif max_warn_ns >= gate["warn_sustained_ns"] or (
                state == "warn" and now - warn_since >= gate["warn_sustained_ns"]):
            reason = "sustained native memory pressure warn"
    return {"reason": reason, "warn_since": warn_since, "critical_seen": critical_seen,
            "swap_limit": limit, "pressure_state": state, "max_warn_ns": max_warn_ns}


def execution_stop(values, baseline, gate, pressure_state="unknown", warn_since=None, now=None,
                   pressure_available=None):
    """Compatibility wrapper over the authoritative evaluator."""
    verdict = evaluate_execution(values, baseline, gate, pressure_state, warn_since, now,
                                 pressure_available=pressure_available)
    return verdict["reason"], verdict["warn_since"]
