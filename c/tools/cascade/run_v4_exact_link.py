"""Execute frozen sealed-object links once; never execute produced PE files."""
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
import time

from analyze_v4_closure import sha, nm_symbols
from freeze_v4_exact_link import commands
from run_regression import OUT, OwnedJob
from run_v4_head_closure import project


def coff_strong(path):
    """Read COFF external definitions; distinguish linker-selectable COMDAT."""
    data = path.read_bytes()
    machine, count, _, pointer, symbols, optional, _ = struct.unpack_from("<HHIIIHH", data)
    assert machine == 0x8664 and optional == 0, "Expected AMD64 COFF object"
    assert pointer + 18 * symbols + 4 <= len(data)
    sections = [struct.unpack_from("<I", data, 20 + i * 40 + 36)[0] for i in range(count)]
    strings = pointer + 18 * symbols
    length = struct.unpack_from("<I", data, strings)[0]
    assert strings + length <= len(data)
    strong, comdat = set(), set()
    i = 0
    while i < symbols:
        at = pointer + 18 * i
        raw_name, value, section, _, storage, aux = struct.unpack_from("<8sIhHBB", data, at)
        if raw_name[:4] == b"\0" * 4:
            offset = struct.unpack_from("<I", raw_name, 4)[0]
            assert 4 <= offset < length
            end = data.index(b"\0", strings + offset, strings + length)
            name = data[strings + offset:end].decode("ascii")
        else:
            name = raw_name.rstrip(b"\0").decode("ascii")
        if storage == 2 and (section > 0 or section == -1 or (section == 0 and value)):
            assert section <= count
            (comdat if section > 0 and sections[section - 1] & 0x1000 else strong).add(name)
        i += aux + 1
    assert i == symbols
    return strong, comdat


def undefined_projects(text):
    names = re.findall(r"undefined reference to [`'\u2018\u2019\"]+([A-Za-z_]\w*)", text)
    return sorted(project(set(names)))


def pe_amd64(path):
    data = path.read_bytes()
    assert data[:2] == b"MZ"
    at = struct.unpack_from("<I", data, 0x3c)[0]
    assert data[at:at + 4] == b"PE\0\0"
    assert struct.unpack_from("<H", data, at + 4)[0] == 0x8664
    return True


def main():
    target = OUT / "V4-exact-object-link-results.json"
    assert not target.exists(), "No retry/overwrite"
    start = time.monotonic()
    plan_path = OUT / "V4-exact-object-link-plan.json"
    plan = json.loads(plan_path.read_text())
    r = {"id": plan["id"], "plan_sha256": sha(plan_path), "driver_sha256": sha(Path(__file__)),
         "complete": False, "steps": [], "stages": {}, "test_compilations": 0, "nm_commands": 0,
         "link_commands": 0, "provider_rebuilds": 0, "preprocess_commands": 0, "native_runs": 0,
         "GPU_jobs": 0, "full_regression_retries": 0, "automatic_retries": 0,
         "integrated": False, "old_negative_waived": False, "G5": "HOLD"}
    private = c = None
    copied = {}

    def checkpoint():
        r["wall_s"] = time.monotonic() - start
        target.write_text(json.dumps(r, indent=2) + "\n", encoding="utf-8")

    checkpoint()
    try:
        for name, digest in plan["evidence_sha256"].items():
            assert sha(OUT / name) == digest, "Evidence drift: " + name
        for row in plan["tool_seals"] + plan["runtime_link_input_seals"]:
            assert sha(Path(row["path"])) == row["sha256"], "Tool/library drift"
        base = json.loads((OUT / "V4-symbol-closure-analysis.json").read_text())
        old = json.loads((OUT / "C-cache-continuation-results-v2.json").read_text())
        cache = Path(old["private_directory"]) / "c"
        inputs = {**base["native_input_seals"], **base["source_seals"]}
        parent = json.loads((OUT / "V4-matched-link-plan.json").read_text())
        cc, a, b = commands(parent["original_link_command"], plan["original_objects"], plan["provider_objects"])
        assert cc == plan["compile_command"] and [a, b] == [x["command"] for x in plan["arms"]]
        assert len(plan["objects"]) == 24 and len(inputs) == plan["input_count_verified"]
        private = Path(tempfile.mkdtemp(prefix="cascade-v4-exact-link-",
                         dir=Path(os.environ["LOCALAPPDATA"]) / "Temp/opencode"))
        c = private / "c"
        for name, digest in inputs.items():
            assert sha(cache / name) == digest, "Input drift: " + name
            dest = c / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cache / name, dest)
            assert sha(dest) == digest
            copied[name] = digest
        for row in plan["objects"]:
            src = Path(row["source_path"])
            assert sha(src) == row["sha256"]
            dest = c / row["copy_as"]
            assert not dest.exists()
            shutil.copy2(src, dest)
            assert sha(dest) == row["sha256"]
            copied[row["copy_as"]] = row["sha256"]
        # Replay saved global symbols, excluding qualification controls.
        tables = [(set(row["definitions"]), set(row["undefined"])) for row in base["object_rows"]]
        for filename, key in (("V4-helper-summary.json", "helper_nm"),
                              ("V4-engine-config-summary.json", "helper_nm")):
            tables.append(nm_symbols(json.loads((OUT / filename).read_text())[key]))
        hybrid = json.loads((OUT / "V4-hybrid-state-qualification-results.json").read_text())
        tables.append(nm_symbols(hybrid["cells"]["T1D1"]["nm"]))
        head = json.loads((OUT / "V4-head-cache-closure-results.json").read_text())
        tables.append(nm_symbols(head["nm_stdout"]))
        index = json.loads((OUT / "V4-indexer-closure-results.json").read_text())
        tables.append(nm_symbols(index["objects"]["indexer"]["nm"]))
        comp = json.loads((OUT / "V4-indexer-continuation-results.json").read_text())
        tables.append(nm_symbols(comp["compressor_nm"]))
        d_a = set().union(*(d for d, u in tables[:18]))
        u_a = set().union(*(u for d, u in tables[:18]))
        d_b = set().union(*(d for d, u in tables))
        u_b = set().union(*(u for d, u in tables))
        assert sorted(project(u_a - d_a)) == plan["arms"][0]["expected_project_undefined"]
        assert not project(u_b - d_b)
        owners, comdats = {}, {}
        for row in plan["objects"]:
            strong, weak = coff_strong(c / row["copy_as"])
            for symbol in strong:
                assert symbol not in owners, "Strong duplicate: " + symbol
                owners[symbol] = row["copy_as"]
            comdats[row["copy_as"]] = sorted(weak)
        keep = {"systemroot", "windir", "comspec", "temp", "tmp", "path", "pathext",
                "appdata", "localappdata", "userprofile", "programdata"}
        env = {k: v for k, v in os.environ.items() if k.lower() in keep}
        env.update(plan["environment"])
        env["PATH"] = str(Path(cc[0]).parent) + os.pathsep + env["PATH"]
        r.update(private_directory=str(private), cwd=str(c), environment=env,
                 inputs_verified=len(inputs), objects_verified=len(plan["objects"]),
                 comdat_definitions=comdats, strong_symbol_collisions=[])
        r["stages"]["S0-identity-copy-ownership"] = True
        checkpoint()

        def unchanged():
            assert all(sha(c / name) == digest for name, digest in copied.items()), "Copied input drift"
            assert all(sha(Path(row["source_path"])) == row["sha256"] for row in plan["objects"])
            assert all(sha(cache / name) == digest for name, digest in inputs.items())
            assert all(sha(OUT / name) == digest for name, digest in plan["evidence_sha256"].items())

        def run(words, label, cap):
            unchanged()
            remaining = min(cap, plan["limits"]["total_wall_s"] - (time.monotonic() - start))
            assert remaining > 0, "Budget exhausted"
            log = private / (label + ".log")
            began, proc, job, timed_out = time.monotonic(), None, OwnedJob(), False
            try:
                with log.open("xb") as stream:
                    proc = subprocess.Popen(words, cwd=c, env=env, stdout=stream, stderr=subprocess.STDOUT)
                    job.assign(proc)
                    try:
                        proc.wait(timeout=remaining)
                    except subprocess.TimeoutExpired:
                        timed_out = True
            finally:
                job.close()
                if proc:
                    proc.wait(timeout=10)
            text = log.read_text(encoding="utf-8", errors="replace")
            row = {"label": label, "command": words, "exit_code": proc.returncode,
                   "timed_out": timed_out, "owned_job_closed": True, "wall_s": time.monotonic() - began,
                   "log_sha256": sha(log), "output": text}
            r["steps"].append(row)
            checkpoint()
            unchanged()
            assert not timed_out, "Timeout HOLD: " + label
            return row

        assert not any((c / n).exists() for n in ("common-test.o", "A-original.exe", "B-provider.exe"))
        r["test_compilations"] += 1
        step = run(cc, "compile-test", plan["limits"]["compile_timeout_s"])
        assert step["exit_code"] == 0, "Test compile HOLD"
        copied["common-test.o"] = sha(c / "common-test.o")
        copied["common-test.o.d"] = sha(c / "common-test.o.d")
        r.update(test_object_sha256=copied["common-test.o"], test_depfile_sha256=copied["common-test.o.d"])
        r["nm_commands"] += 1
        step = run(plan["test_nm_command"], "nm-test", plan["limits"]["nm_timeout_s"])
        assert step["exit_code"] == 0, "Test nm HOLD"
        d, u = nm_symbols(step["output"])
        r.update(test_nm=step["output"], test_project_exports=sorted(project(d)), test_project_undefined=sorted(project(u)))
        strong, weak = coff_strong(c / "common-test.o")
        r["test_comdat_definitions"] = sorted(weak)
        assert not (strong & set(owners)), "Test strong symbol collision"
        assert not (project(d) & project(d_b)), "Test project export collision"
        missing_a = sorted(project((u_a | u) - (d_a | d)))
        missing_b = sorted(project((u_b | u) - (d_b | d)))
        r.update(prelink_A_missing=missing_a, prelink_B_missing=missing_b)
        checkpoint()
        assert missing_a == plan["arms"][0]["expected_project_undefined"], "Test altered A oracle"
        assert not missing_b, "Test adds uncovered project names"
        r["stages"]["S1-shared-test-admission"] = True
        r["link_commands"] += 1
        step = run(a, "A-original", plan["limits"]["link_timeout_per_arm_s"])
        names = undefined_projects(step["output"])
        r["A_project_undefined"] = names
        checkpoint()
        assert step["exit_code"] != 0, "Original unexpectedly linked"
        assert names == plan["arms"][0]["expected_project_undefined"], "A missing-name mismatch"
        assert "multiple definition" not in step["output"].lower(), "A duplicate diagnostic"
        r["stages"]["S2-A-expected-failure"] = True
        r["link_commands"] += 1
        step = run(b, "B-provider", plan["limits"]["link_timeout_per_arm_s"])
        assert step["exit_code"] == 0, "B link HOLD"
        r["B_valid_x86_64_PE"] = pe_amd64(c / "B-provider.exe")
        r["B_executable_sha256"] = sha(c / "B-provider.exe")
        r["stages"]["S3-B-link"] = True
        unchanged()
        r.update(complete=True, all_inputs_unchanged=True, old_negatives_unchanged=True,
                 decision="MATCHED_PRIVATE_LINK_CLOSURE_PASS; no native execution/integration/regression/G5")
    except BaseException as exc:
        r["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        checkpoint()
        print(json.dumps({key: r.get(key) for key in ("id", "complete", "stages", "test_compilations",
            "nm_commands", "link_commands", "provider_rebuilds", "A_project_undefined",
            "B_valid_x86_64_PE", "native_runs", "wall_s", "decision", "error", "G5")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
