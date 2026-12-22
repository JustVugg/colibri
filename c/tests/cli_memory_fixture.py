"""Run the real plan/doctor CLI against known memory inputs, not the test runner's cgroup."""
import functools
from pathlib import Path
import runpy
import sys
import tempfile
from unittest import mock


def memory_inputs(directory):
    root = Path(directory)
    meminfo, membership = root / "meminfo", root / "membership"
    # Bytes, not text: a Windows Python writes text with CRLF line ends, which no procfs or cgroupfs file has.
    meminfo.write_bytes(b"MemAvailable: 16777216 kB\n")  # 16 GiB on the host
    membership.write_bytes(b"0::/worker\n")
    cgroup = root / "cgroup"
    worker = cgroup / "worker"
    worker.mkdir(parents=True)
    (worker / "memory.max").write_bytes(f"{9 << 30}\n".encode("ascii"))
    (worker / "memory.current").write_bytes(f"{1 << 30}\n".encode("ascii"))
    # No mountinfo: the supported fixed-root layout. Never consult the real cgroupfs.
    return dict(meminfo_path=meminfo, proc_cgroup_path=membership, cgroup_root=cgroup,
                proc_mountinfo_path=root / "absent-mountinfo")


def cli_with_memory(*args):
    return [sys.executable, str(Path(__file__).resolve()), *args]


if __name__ == "__main__":
    c_dir = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(c_dir))
    import resource_plan

    with tempfile.TemporaryDirectory() as tmp:
        probe = functools.partial(resource_plan.memory_available, **memory_inputs(tmp))
        with mock.patch.object(resource_plan, "memory_available", probe):
            runpy.run_path(str(c_dir / "coli"), run_name="__main__")
