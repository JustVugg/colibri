"""Darwin continuous memory observations for a dedicated experiment process group."""
import ctypes as C
import json
import math
import os
import platform
import re
import signal
import subprocess
import sys
import threading
import time

import c30e_e1_resource_policy as resource_policy

MIB = 1 << 20


class Swap(C.Structure):
    _fields_ = [(name, C.c_uint64) for name in ("total", "available", "used")] + [
        ("page_size", C.c_uint32), ("encrypted", C.c_int)]


class VM(C.Structure):
    _fields_ = (
        [(name, C.c_uint32) for name in ("free", "active", "inactive", "wired")] +
        [(name, C.c_uint64) for name in ("zero", "reactivations", "pageins", "pageouts",
                                         "faults", "cow", "lookups", "hits", "purges")] +
        [("purgeable", C.c_uint32), ("speculative", C.c_uint32)] +
        [(name, C.c_uint64) for name in ("decompressions", "compressions", "swapins", "swapouts")] +
        [(name, C.c_uint32) for name in ("compressor", "throttled", "external", "internal")] +
        [("uncompressed", C.c_uint64), ("swapped", C.c_uint64)] +
        [("tag_pages", C.c_uint64 * 16)]
    )


class Usage(C.Structure):
    _fields_ = [("uuid", C.c_uint8 * 16)] + [
        (name, C.c_uint64) for name in ("user", "system", "pkg_idle", "interrupt",
                                        "pageins", "wired", "rss", "footprint", "start", "exit")]


class DarwinMemoryPressure:
    """Native libdispatch memory-pressure observer (Darwin supervisor only).

    Events are delivered asynchronously on a private serial queue into a
    lightweight in-process queue; no helper process is spawned and no generic
    inference, server, planner or build path imports this class. The initial
    state comes from an independent validated native sysctl observation, never
    from the absence of a dispatch event.
    """
    NORMAL, WARN, CRITICAL = 0x01, 0x02, 0x04
    FLAG_STATE = {NORMAL: "normal", WARN: "warn", CRITICAL: "critical"}
    LEVEL_STATE = resource_policy.PRESSURE_LEVEL_STATE

    def __init__(self):
        if sys.platform != "darwin" or platform.system() != "Darwin":
            raise OSError("native memory pressure observer requires Darwin")
        lib = C.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
        self._lib = lib
        lib.sysctlbyname.argtypes = [C.c_char_p, C.c_void_p, C.POINTER(C.c_size_t),
                                     C.c_void_p, C.c_size_t]
        lib.dispatch_queue_create.restype = C.c_void_p
        lib.dispatch_queue_create.argtypes = [C.c_char_p, C.c_void_p]
        lib.dispatch_source_create.restype = C.c_void_p
        lib.dispatch_source_create.argtypes = [C.c_void_p, C.c_ulong, C.c_ulong, C.c_void_p]
        lib.dispatch_source_set_event_handler_f.argtypes = [C.c_void_p, C.c_void_p]
        lib.dispatch_source_set_cancel_handler_f.argtypes = [C.c_void_p, C.c_void_p]
        lib.dispatch_source_get_data.restype = C.c_ulong
        lib.dispatch_source_get_data.argtypes = [C.c_void_p]
        lib.dispatch_resume.argtypes = [C.c_void_p]
        lib.dispatch_source_cancel.argtypes = [C.c_void_p]
        lib.dispatch_release.argtypes = [C.c_void_p]
        lib.dispatch_sync_f.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p]
        self._lock = threading.Lock()
        self.events = []
        self._state = None
        self._initial_state, self._initial_method = self._read_native_state()
        self._state = self._initial_state
        source_type = C.addressof(C.c_void_p.in_dll(
            lib, "_dispatch_source_type_memorypressure"))
        self._queue = lib.dispatch_queue_create(b"c30e.e1.memory-pressure", None)
        if not self._queue:
            raise OSError("dispatch queue creation failed")
        self._callback = C.CFUNCTYPE(None, C.c_void_p)(self._on_event)
        self._cancel_callback = C.CFUNCTYPE(None, C.c_void_p)(self._on_cancel)
        self._source = lib.dispatch_source_create(
            source_type, 0, self.NORMAL | self.WARN | self.CRITICAL, self._queue)
        if not self._source:
            lib.dispatch_release(C.c_void_p(self._queue))
            self._queue = None
            raise OSError("dispatch memory pressure source creation failed")
        self._cancelled = False
        lib.dispatch_source_set_event_handler_f(self._source, self._callback)
        lib.dispatch_source_set_cancel_handler_f(self._source, self._cancel_callback)
        self.started_ns = monotonic_ns()
        lib.dispatch_resume(self._source)
        self.available = True
        self.closed = False
        self._cleanup = {"closed": False, "cancel_observed": False,
                         "callback_lifetime_verified": False,
                         "cleanup_verified": False, "spawned_processes": []}
        self._append("observer_start", state=self._state,
                     method=self._initial_method,
                     subscribed=["normal", "warn", "critical"])

    def _read_native_state(self):
        level = C.c_int()
        size = C.c_size_t(C.sizeof(level))
        if self._lib.sysctlbyname(b"kern.memorystatus_vm_pressure_level",
                                  C.byref(level), C.byref(size), None, 0) or \
                size.value != C.sizeof(level):
            raise OSError("native memory pressure level unavailable")
        state = self.LEVEL_STATE.get(level.value)
        if state not in ("normal", "warn", "critical"):
            raise OSError(f"unrecognized native memory pressure level {level.value}")
        return state, "libSystem.sysctlbyname(kern.memorystatus_vm_pressure_level)"

    def _append(self, kind, **fields):
        event = {"kind": kind, "monotonic_ns": monotonic_ns(),
                 "wall_ns": time.time_ns(), "state": self._state, **fields}
        with self._lock:
            self.events.append(event)
        return event

    def _on_event(self, source):
        # *_handler_f receives the source's context, not the source handle.
        try:
            self.record_event(self._lib.dispatch_source_get_data(self._source) & 0x07)
        except Exception as exc:
            self.error = f"dispatch callback failed: {exc!r}"
            self.available = False

    def record_event(self, flags, at_ns=None):
        """Record a delivered event; callable by focused controls without pressure."""
        flags = int(flags) & 0x07
        state = None
        for flag in (self.CRITICAL, self.WARN, self.NORMAL):
            if flags & flag:
                state = self.FLAG_STATE[flag]
                break
        with self._lock:
            self._state = state if state in ("normal", "warn", "critical") else "unknown"
            self.events.append({"kind": "pressure_transition",
                                "monotonic_ns": at_ns if at_ns is not None else monotonic_ns(),
                                "wall_ns": time.time_ns(), "flags": flags, "state": self._state})

    def _on_cancel(self, source):
        self._cancelled = True

    @property
    def state(self):
        with self._lock:
            return self._state if self.available else "unknown"

    def drain(self):
        with self._lock:
            events, self.events = self.events, []
        return events

    def close(self):
        if self.closed:
            return dict(self._cleanup)
        cancel_observed = False
        lifetime_verified = False
        if self._source:
            self._lib.dispatch_source_cancel(self._source)
            for _ in range(50):
                if self._cancelled:
                    break
                time.sleep(0.01)
            cancel_observed = bool(self._cancelled)
            if cancel_observed:
                # A cancel callback setting a flag is not proof its ctypes
                # trampoline has returned. Fence the private serial queue.
                fence = C.CFUNCTYPE(None, C.c_void_p)(lambda context: None)
                self._lib.dispatch_sync_f(self._queue, None, fence)
                # Callbacks are kept referenced until after both releases.
                self._lib.dispatch_release(C.c_void_p(self._source))
                self._lib.dispatch_release(C.c_void_p(self._queue))
                lifetime_verified = True
        with self._lock:
            self._state = "unknown"
            self.events.append({"kind": "observer_stop", "monotonic_ns": monotonic_ns(),
                                "wall_ns": time.time_ns(), "state": "unknown",
                                "cancel_observed": cancel_observed,
                                "callback_lifetime_verified": lifetime_verified})
        self.available = False
        self.closed = True
        self._cleanup = {"closed": True, "cancel_observed": cancel_observed,
                         "callback_lifetime_verified": lifetime_verified,
                         "cleanup_verified": lifetime_verified and cancel_observed,
                         "spawned_processes": []}
        return dict(self._cleanup)


def monotonic_ns():
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC)


class UnavailablePressure:
    """Explicit unavailable/unknown observation; never implies NORMAL."""
    available = False
    state = "unknown"

    def __init__(self, error):
        self.error = error

    def drain(self):
        return []

    def close(self):
        return {"closed": True, "cancel_observed": None, "spawned_processes": [],
                "callback_lifetime_verified": True, "cleanup_verified": True,
                "unavailable": self.error}


class DarwinMemory:
    def __init__(self):
        lib = C.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
        self.sysctl = lib.sysctlbyname
        self.sysctl.argtypes = [C.c_char_p, C.c_void_p, C.POINTER(C.c_size_t),
                                C.c_void_p, C.c_size_t]
        self.stats = lib.host_statistics64
        self.host_port = lib.mach_host_self()
        self.list_pids = lib.proc_listpids
        self.usage = lib.proc_pid_rusage
        self.page_size = os.sysconf("SC_PAGE_SIZE")

    def close(self):
        lib = C.CDLL("/usr/lib/libSystem.B.dylib")
        task = C.c_uint.in_dll(lib, "mach_task_self_")
        lib.mach_port_deallocate(task, self.host_port)

    def read_sysctl(self, name, value):
        size = C.c_size_t(C.sizeof(value))
        if self.sysctl(name.encode(), C.byref(value), C.byref(size), None, 0) or size.value != C.sizeof(value):
            raise OSError(f"unavailable sysctl: {name}")
        return value

    def host(self):
        # Same kernel percentage used by memory_pressure -Q. Raw free pages
        # from host_statistics64 are a different metric and cannot replace it.
        free = self.read_sysctl("kern.memorystatus_level", C.c_int()).value
        swap = self.read_sysctl("vm.swapusage", Swap()).used
        if not 0 <= free <= 100:
            raise OSError(f"invalid memorystatus level: {free}")
        out = {"free": free, "swap": swap / MIB, "swap_bytes": swap}
        try:
            out["pressure_level"] = self.read_sysctl(
                "kern.memorystatus_vm_pressure_level", C.c_int()).value
        except OSError:
            out["pressure_level"] = None
        vm = VM()
        count = C.c_uint(C.sizeof(vm) // 4)
        if not self.stats(self.host_port, 4, C.byref(vm), C.byref(count)) and count.value * 4 >= VM.swapped.offset:
            out.update(compressed_bytes=vm.compressor * self.page_size,
                       compressor_uncompressed_pages=vm.uncompressed,
                       pageins=vm.pageins, pageouts=vm.pageouts)
        else:
            out.update(compressed_bytes=None, compressor_uncompressed_pages=None,
                       pageins=None, pageouts=None)
        return out

    def group(self, pgid):
        # Only the session/process group created by Popen(start_new_session=True).
        # A full buffer is retried; children that deliberately detach are outside
        # this ownership contract.
        size = 16
        while True:
            pids = (C.c_int * size)()
            used = self.list_pids(2, pgid, pids, C.sizeof(pids))  # PROC_PGRP_ONLY
            if used < 0:
                raise OSError("proc_listpids failed")
            if used < C.sizeof(pids):
                return [pid for pid in pids[:used // C.sizeof(C.c_int)] if pid > 0]
            size *= 2

    def process(self, pid):
        data = Usage()
        if self.usage(pid, 0, C.byref(data)):
            return {"pid": pid, "start_abstime": None, "rss_bytes": None,
                    "physical_footprint_bytes": None, "exit_abstime": None}
        return {"pid": pid, "start_abstime": data.start, "rss_bytes": data.rss,
                "physical_footprint_bytes": data.footprint, "exit_abstime": data.exit}


MARKER = re.compile(rb"^C30E_MEM (\d+) (\d+) ([a-z_]+) (-|\d+)$")
FIXTURE_MARKER = re.compile(rb"^PHASE ([a-z_]+) (begin|end)\b")


def run_monitored(cmd, *, env, log, observations, arm, timeout, interval=0.5,
                   fast_loading=False, swap_limit=None, swap_growth=None,
                   admission_swap=2600, host=None, stop_on_log=None,
                   policy=None, pressure=None):
    """Run one owned arm; retain baseline, periodic samples, phase events and recovery."""
    if not math.isfinite(interval) or interval <= 0 or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("sampling interval and timeout must be finite and positive")
    if platform.system() != "Darwin" or sys.platform != "darwin":
        raise RuntimeError("qualified supervisor is Darwin-only; no native facilities initialized")
    # Do not spawn a child if the only non-reaping PID/PGID ownership anchor is
    # unavailable. The runner additionally tests WNOWAIT behavior with a real
    # model-free child before target mode; this guard protects direct callers.
    if not callable(getattr(os, "waitid", None)) or any(
        not isinstance(getattr(os, name, None), int)
        for name in ("P_PID", "WEXITED", "WNOHANG", "WNOWAIT")
    ):
        raise RuntimeError("Darwin waitid/WNOWAIT capability missing; refused before launch")
    native = DarwinMemory()
    owns_pressure = pressure is None
    if owns_pressure:
        try:
            pressure = DarwinMemoryPressure()
        except OSError as exc:
            pressure = UnavailablePressure(str(exc))
    try:
        with open(log, "xb") as writer, open(log, "rb") as reader, open(observations, "x") as output:
            result = _observe(native, host or native.host, cmd, env, writer, reader, output,
                              arm, timeout, interval, fast_loading, swap_limit, swap_growth,
                              admission_swap, stop_on_log, pressure, policy)
            if owns_pressure:
                closed = pressure.close()
                result["observer_cleanup"] = closed
                # Cancellation fences the final callbacks. Include transitions
                # delivered after the last sample before accepting the verdict.
                tail = [e for e in pressure.drain()
                        if e.get("kind") == "pressure_transition"]
                result["pressure"]["events"].extend(tail)
                verdict = resource_policy.evaluate_execution(
                    result["after"], result["baseline"], policy or {},
                    result["pressure"]["state"],
                    pressure_events=result["pressure"]["events"],
                    pressure_available=result["pressure"]["available"],
                    critical_seen=result["pressure"]["critical_seen"],
                    max_warn_ns=result["pressure"]["max_warn_ns"])
                result["stop"] = result["stop"] or verdict["reason"]
                if policy and policy.get("require_pressure_normal") and not closed.get(
                        "cleanup_verified"):
                    result["stop"] = result["stop"] or "mandatory observer cleanup unverified"
                for event in tail:
                    output.write(json.dumps({"kind": "pressure", "event": event}) + "\n")
                output.write(json.dumps({"kind": "observer_close", "monotonic_ns": monotonic_ns(),
                                         "arm": arm, **closed}, sort_keys=True) + "\n")
                output.flush()
            return result
    finally:
        native.close()
        if owns_pressure:
            pressure.close()


def _observe(native, host, cmd, env, writer, reader, output, arm, timeout, interval,
             fast_loading, swap_limit, swap_growth, admission_swap, stop_on_log,
             pressure, policy):
    phase, pid, previous, remainder = "baseline", None, None, b""
    baseline, peaks, minimum_free = {}, {}, None
    pressure_state = pressure.state if pressure.available else "unknown"
    warn_since, pressure_transitions, pressure_events = None, [], []
    critical_seen, max_warn_ns = False, 0
    engine_phases = []
    last, max_gap, sample_count, sample_cpu_ns = None, 0, 0, 0
    deadline_misses, max_sample_ns = 0, 0
    active_elapsed_ns = active_cpu_ns = 0
    log_stop = None

    def emit(kind, **fields):
        record = {"kind": kind, "monotonic_ns": monotonic_ns(), "arm": arm,
                  "target_pid": pid, "phase": phase, **fields}
        output.write(json.dumps(record, allow_nan=False) + "\n")
        output.flush()
        return record

    def absorb_pressure():
        events = pressure.drain()
        for event in events:
            pressure_transitions.append(event)
            pressure_events.append(event)
            emit("pressure", event=event)

    def markers():
        nonlocal phase, remainder, log_stop
        lines = (remainder + reader.read()).split(b"\n")
        remainder = lines.pop()
        for line in lines:
            if stop_on_log and stop_on_log(line):
                log_stop = "device error in owned process log"
            m = MARKER.fullmatch(line)
            fixture = FIXTURE_MARKER.match(line)
            if m and int(m[2]) == pid:
                phase = m[3].decode()
                engine_phases.append(phase)
                allocated = int(m[4]) if m[4] != b"-" else None
                emit("phase", engine_monotonic_ns=int(m[1]), metal_allocated_bytes=allocated)
                if allocated is not None:
                    key = "metal_allocated_boundary_bytes"
                    peaks[key] = max(peaks.get(key, 0), allocated)
            elif fixture:
                phase = "_".join(x.decode() for x in fixture.groups())
                allocation = re.search(rb"\bgpu_used=(\d+)", line)
                allocated = int(allocation[1]) if allocation else None
                emit("phase", source="fixture_log", metal_allocated_bytes=allocated)
                if allocated is not None:
                    key = "metal_allocated_boundary_bytes"
                    peaks[key] = max(peaks.get(key, 0), allocated)

    def sample(pids=()):
        nonlocal baseline, previous, last, max_gap, sample_count, minimum_free
        nonlocal sample_cpu_ns, max_sample_ns, pressure_state
        start, cpu = monotonic_ns(), time.process_time_ns()
        markers()
        absorb_pressure()
        pressure_state = pressure.state if pressure.available else "unknown"
        try:
            values = host()
        except OSError as exc:
            emit("measurement_error", error=str(exc))
            raise
        if values.get("free") is None or values.get("swap") is None:
            emit("measurement_error", error="missing free percentage or swap")
            raise OSError("missing free percentage or swap")
        # The sysctl pressure level is read on every sample independently of
        # dispatch delivery. Record it as a timestamped native observation so
        # WARN/CRITICAL are never lost when the callback stays quiet.
        sampled_state = resource_policy.pressure_state_from_level(
            values.get("pressure_level")) or "unknown"
        sampled_event = {"kind": "pressure_sample", "monotonic_ns": start,
                         "wall_ns": time.time_ns(), "state": sampled_state,
                         "level": values.get("pressure_level"),
                         "source": "sampled_sysctl"}
        pressure_events.append(sampled_event)
        emit("pressure", event=sampled_event)
        if not baseline:
            baseline = values
        processes = [native.process(p) for p in pids]
        totals = {}
        for key in ("rss_bytes", "physical_footprint_bytes"):
            measurements = [p[key] for p in processes]
            totals[key] = sum(measurements) if all(x is not None for x in measurements) else None
        delta_keys = ("swap_bytes", "pageins", "pageouts", "compressed_bytes")
        def deltas(reference):
            return {k: values[k] - reference[k] if values.get(k) is not None and
                    reference.get(k) is not None else None for k in delta_keys}
        for key, value in {**values, **totals, "swap_delta_bytes": deltas(baseline)["swap_bytes"]}.items():
            if value is not None:
                peaks[key] = max(peaks.get(key, value), value)
        minimum_free = min(values["free"], minimum_free if minimum_free is not None else values["free"])
        gap = start - last if last is not None else None
        max_gap = max(max_gap, gap or 0)
        last = start
        emit("sample", host=values, processes=processes, group_totals=totals, gap_ns=gap,
             baseline_delta=deltas(baseline), previous_delta=deltas(previous or baseline))
        previous = values
        sample_count += 1
        sample_cpu_ns += time.process_time_ns() - cpu
        max_sample_ns = max(max_sample_ns, monotonic_ns() - start)
        return values

    def resource_stop(values):
        nonlocal warn_since, critical_seen, max_warn_ns
        if policy:
            gate = policy
        else:
            gate = {"execution_free": 20}
            if swap_limit is not None:
                gate["swap_limit"] = swap_limit
            if swap_growth is not None:
                gate["swap_growth"] = swap_growth
        # Evaluate availability at the moment of the decision, never from a
        # value cached at observer initialization.
        available = pressure.available
        state = pressure.state if available else "unknown"
        verdict = resource_policy.evaluate_execution(
            values, baseline, gate, state, warn_since, monotonic_ns(),
            pressure_events=pressure_events, pressure_available=available,
            critical_seen=critical_seen, max_warn_ns=max_warn_ns)
        warn_since = verdict["warn_since"]
        critical_seen = verdict["critical_seen"]
        max_warn_ns = verdict["max_warn_ns"]
        return verdict["reason"]

    def checked_group():
        return sorted(native.group(pid))

    stop, exit_code, cleanup = None, None, {"launched": False}
    pre_admission = None
    started, cpu_start = monotonic_ns(), time.process_time_ns()
    if policy and policy.get("pre_admission_samples", 1) > 1:
        readings, states = [], []
        try:
            for index in range(policy["pre_admission_samples"]):
                if index:
                    time.sleep(policy["pre_admission_interval_s"])
                reading = host()
                readings.append(reading)
                observed = pressure.state if pressure.available else "unknown"
                states.append(resource_policy.combined_pressure_state(reading, observed))
                absorb_pressure()
            swaps = [reading.get("swap") for reading in readings]
            valid = all(swap is not None for swap in swaps)
            delta = max(swaps) - min(swaps) if valid else None
            stable = valid and delta <= policy["stable_swap_delta_mib"]
            pressure_ok = not policy.get("require_pressure_normal") or all(
                state == "normal" for state in states)
            pre_admission = {"samples": readings, "pressure_states": states,
                             "swap_delta_mib": delta, "stable": stable,
                             "pressure_ok": pressure_ok}
            emit("pre_admission", **pre_admission)
            if not stable or not pressure_ok:
                stop = "pre-admission stability or pressure control failed"
        except (OSError, KeyError, TypeError) as exc:
            stop = f"pre-admission observation failed: {type(exc).__name__}: {exc}"
    try:
        if not stop:
            sample()
    except OSError as exc:
        stop = f"baseline failed: {exc}"
    admission_free = policy.get("admission_free", 40) if policy else 40
    admission_limit = policy.get("admission_swap", admission_swap) if policy else admission_swap
    if not stop and (baseline["free"] < admission_free or baseline["swap"] > admission_limit):
        stop = "pre-launch admission fail"
    if not stop and policy and policy.get("require_pressure_normal") and (
            not pressure.available or resource_policy.combined_pressure_state(
                baseline, pressure.state) != "normal"):
        stop = "native memory pressure not NORMAL at admission"
    if not stop:
        stop = resource_stop(baseline)

    if not stop:
        launch_time = monotonic_ns()
        launch_cpu = time.process_time_ns()
        proc = subprocess.Popen(cmd, env=env, stdout=writer, stderr=subprocess.STDOUT,
                                start_new_session=True)
        pid = proc.pid
        phase = "loading"
        signals, signal_errors = [], []

        def send(sig):
            try:
                os.killpg(pid, sig)
                signals.append(sig.name)
            except ProcessLookupError:
                pass
            except OSError as exc:
                # Darwin may return EPERM when an unreaped zombie is the
                # group's only member. Record any failure and verify liveness.
                signal_errors.append({"signal": sig.name, "errno": exc.errno})

        try:
            due = launch_time
            emit("phase")
            while not os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT):
                now = monotonic_ns()
                if now - launch_time > timeout * 1e9:
                    stop = f"timeout>{timeout}s"
                    break
                if now >= due:
                    stop = resource_stop(sample(checked_group())) or log_stop
                    if stop:
                        break
                    period = int((min(interval, 0.25) if fast_loading and phase in
                                  ("loading", "registration", "registered", "prefill") else interval) * 1e9)
                    if now - due >= period:
                        deadline_misses += 1
                    due = now + period
                time.sleep(max(0, min(0.05, (due - monotonic_ns()) / 1e9)))
            if not stop and monotonic_ns() - launch_time > timeout * 1e9:
                stop = f"timeout>{timeout}s"
        except BaseException as exc:
            # Includes programmer errors in the sampler and missing waitid:
            # neither may bypass the owned-group emergency cleanup below.
            stop = f"monitor exception: {type(exc).__name__}: {exc}"
        finally:
            active_elapsed_ns = monotonic_ns() - launch_time
            active_cpu_ns = time.process_time_ns() - launch_cpu
            # Keep the leader unreaped while signalling: its PID/group cannot
            # be reused. Even on exceptions, never clean up by process name.
            def nonreaping_exit():
                nonlocal stop
                try:
                    return os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
                except BaseException as exc:
                    stop = stop or f"non-reaping wait failed: {type(exc).__name__}: {exc}"
                    return None

            leader_exited = nonreaping_exit()
            try:
                children = [p for p in checked_group() if p != pid]
            except BaseException as exc:
                children = None
                stop = stop or f"process-group measurement failed: {type(exc).__name__}: {exc}"
            if children and leader_exited:
                stop = stop or "owned children remained after target exit"
            if stop or not leader_exited or children:
                send(signal.SIGTERM)
                time.sleep(0.1)
                leader_exited = nonreaping_exit()
                if not leader_exited or children is None or children:
                    send(signal.SIGKILL)
            # Check while the group identifier is still anchored to the
            # unreaped leader; reaping it before querying risks PID reuse.
            try:
                survivors = [p for p in checked_group()
                             if p != pid and native.process(p)["exit_abstime"] in (0, None)]
            except BaseException:
                survivors = None
            if survivors is None or survivors:
                stop = stop or "owned group cleanup unverified"
            try:
                exit_code = proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                stop = stop or "owned leader did not exit after signals"
                send(signal.SIGKILL)
                try:
                    exit_code = proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    stop = "owned leader cleanup unverified"
            cleanup = {"launched": True, "pid": pid, "exit": exit_code, "signals": signals,
                       "signal_errors": signal_errors,
                       "children_before_cleanup": children, "live_children_after_signals": survivors}
        markers()
        stop = stop or log_stop
        phase = "recovery"
        emit("phase", **cleanup)
        # Space recovery points as well. The last host snapshot is also the
        # post-arm admission measurement.
        for index in range(3):
            if index:
                time.sleep(interval)
            try:
                reason = resource_stop(sample())
                stop = stop or reason
            except BaseException as exc:
                stop = stop or f"recovery measurement failed: {type(exc).__name__}: {exc}"

    elapsed = monotonic_ns() - started
    summary = {"exit": exit_code, "stop": stop, "cleanup": cleanup, "baseline": baseline,
               "after": previous or {}, "peaks": peaks, "minimum_free": minimum_free,
               "engine_phases": engine_phases,
               "samples": sample_count, "max_gap_ns": max_gap, "max_sample_ns": max_sample_ns,
               "deadline_misses": deadline_misses, "sample_cpu_ns": sample_cpu_ns,
               "observer_cpu_ns": time.process_time_ns() - cpu_start, "elapsed_ns": elapsed,
               "active_elapsed_ns": active_elapsed_ns, "active_observer_cpu_ns": active_cpu_ns,
               "interval_s": interval, "fast_loading": fast_loading,
               "resource_policy": policy["name"] if policy else "legacy-parameters",
               "pre_admission": pre_admission,
                "pressure": {"available": pressure.available,
                            "initial_state": getattr(pressure, "_initial_state", None),
                            "state": pressure_state,
                            "transitions": pressure_transitions,
                            "events": pressure_events,
                            "critical_seen": critical_seen,
                             "warn_since_ns": warn_since,
                             "max_warn_ns": max_warn_ns,
                            "unavailable": getattr(pressure, "error", None)},
               "enforced_swap_limit_mib": resource_policy.relaxed_swap_limit(
                   baseline["swap"]) if policy and policy.get("dynamic_swap_limit")
               and baseline.get("swap") is not None else
               (policy.get("swap_limit") if policy else swap_limit)}
    emit("summary", **summary)
    return summary
