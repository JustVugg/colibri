"""Darwin continuous memory observations for a dedicated experiment process group."""
import ctypes as C
import json
import math
import os
import re
import signal
import subprocess
import time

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


def monotonic_ns():
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC)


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
                   admission_swap=2600, host=None, stop_on_log=None):
    """Run one owned arm; retain baseline, periodic samples, phase events and recovery."""
    if not math.isfinite(interval) or interval <= 0 or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("sampling interval and timeout must be finite and positive")
    # Do not spawn a child if the only non-reaping PID/PGID ownership anchor is
    # unavailable. The runner additionally tests WNOWAIT behavior with a real
    # model-free child before target mode; this guard protects direct callers.
    if not callable(getattr(os, "waitid", None)) or any(
        not isinstance(getattr(os, name, None), int)
        for name in ("P_PID", "WEXITED", "WNOHANG", "WNOWAIT")
    ):
        raise RuntimeError("Darwin waitid/WNOWAIT capability missing; refused before launch")
    native = DarwinMemory()
    try:
        with open(log, "xb") as writer, open(log, "rb") as reader, open(observations, "x") as output:
            return _observe(native, host or native.host, cmd, env, writer, reader, output,
                            arm, timeout, interval, fast_loading, swap_limit, swap_growth,
                            admission_swap, stop_on_log)
    finally:
        native.close()


def _observe(native, host, cmd, env, writer, reader, output, arm, timeout, interval,
             fast_loading, swap_limit, swap_growth, admission_swap, stop_on_log):
    phase, pid, previous, remainder = "baseline", None, None, b""
    baseline, peaks, minimum_free = {}, {}, None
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
        nonlocal sample_cpu_ns, max_sample_ns
        start, cpu = monotonic_ns(), time.process_time_ns()
        markers()
        try:
            values = host()
        except OSError as exc:
            emit("measurement_error", error=str(exc))
            raise
        if values.get("free") is None or values.get("swap") is None:
            emit("measurement_error", error="missing free percentage or swap")
            raise OSError("missing free percentage or swap")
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
        if values["free"] < 20:
            return f"free<20% ({values['free']}%)"
        if swap_limit is not None and values["swap"] > swap_limit:
            return f"swap>{swap_limit}MiB ({values['swap']})"
        if swap_growth is not None and values["swap"] - baseline["swap"] > swap_growth:
            return f"swap increase>{swap_growth}MiB ({baseline['swap']}->{values['swap']})"
        return None

    def checked_group():
        return sorted(native.group(pid))

    stop, exit_code, cleanup = None, None, {"launched": False}
    started, cpu_start = monotonic_ns(), time.process_time_ns()
    try:
        sample()
    except OSError as exc:
        stop = f"baseline failed: {exc}"
    if not stop and (baseline["free"] < 40 or baseline["swap"] > admission_swap):
        stop = "pre-launch admission fail"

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
               "interval_s": interval, "fast_loading": fast_loading}
    emit("summary", **summary)
    return summary
