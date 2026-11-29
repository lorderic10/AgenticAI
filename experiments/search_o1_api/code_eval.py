"""Grade Python against public cases inside a mandatory Bubblewrap sandbox.

Only the system Python runtime, its standard library, shared libraries, and a
read-only submission directory are mounted. There is no host-execution fallback.
This reports public-test success, not success on LiveCodeBench's private tests.
"""

from __future__ import annotations

import ast
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


_CLEAN_ENV = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"}
_MAX_SOURCE_BYTES = 1024 * 1024
_MAX_INPUT_BYTES = 1024 * 1024
_MAX_CASES = 64
_TMP_BYTES = 16 * 1024 * 1024
_PROBE = (
    "import json,os,sys,resource,runpy,bisect,collections,contextlib,functools,heapq,itertools,typing; "
    "assert os.getuid()==65534; "
    "assert not os.path.exists('/home'); "
    "print(json.dumps({'version':sys.version.split()[0]}))"
)

# Expected outputs never enter this process. Limits precede candidate execution.
_DRIVER = r'''
import json, math, os, resource, sys
cpu, memory, output = map(int, sys.argv[2:5])
for kind, limits in (
    (resource.RLIMIT_CPU, (cpu, cpu + 1)),
    (resource.RLIMIT_AS, (memory, memory)),
    (resource.RLIMIT_FSIZE, (output, output)),
    (resource.RLIMIT_NOFILE, (32, 32)),
    (resource.RLIMIT_NPROC, (0, 0)),
    (resource.RLIMIT_CORE, (0, 0)),
):
    resource.setrlimit(kind, limits)
if sys.argv[1] == 'stdin':
    import runpy
    sys.argv = ['/submission/candidate.py']
    runpy.run_path('/submission/candidate.py', run_name='__main__')
else:
    import bisect, collections, contextlib, functools, heapq, itertools, typing
    payload = json.load(sys.stdin)
    namespace = {
        '__name__': 'candidate', '__file__': '/submission/candidate.py',
        'List': typing.List, 'Optional': typing.Optional, 'Tuple': typing.Tuple,
        'Dict': typing.Dict, 'Set': typing.Set, 'Any': typing.Any,
        'deque': collections.deque, 'defaultdict': collections.defaultdict,
        'Counter': collections.Counter, 'cache': functools.cache,
        'lru_cache': functools.lru_cache, 'math': math, 'heapq': heapq,
        'itertools': itertools, 'bisect': bisect, 'collections': collections,
        'functools': functools,
    }
    destination = sys.stdout
    encode = json.dumps
    with open('/submission/candidate.py', encoding='utf-8') as source:
        code = compile(source.read(), '/submission/candidate.py', 'exec')
    # LeetCode debug prints do not become the returned function value.
    with contextlib.redirect_stdout(sys.stderr):
        exec(code, namespace)
        name = payload['fn_name']
        function = namespace.get(name)
        if not callable(function):
            function = getattr(namespace['Solution'](), name)
        result = function(*payload['arguments'])
    destination.write(encode(result, allow_nan=False))
    destination.flush()
'''


def _runtime_config() -> dict[str, Any]:
    """Inspect a trusted system interpreter, never candidate code."""
    if sys.platform != "linux":
        return {"available": False, "reason": "Bubblewrap requires Linux."}
    bwrap = shutil.which("bwrap", path="/usr/bin:/bin")
    python = Path("/usr/bin/python3")
    if not bwrap or not python.is_file():
        return {"available": False, "reason": "Bubblewrap or system Python is missing."}
    python = python.resolve()
    query = (
        "import json,sys,sysconfig; print(json.dumps({"
        "'stdlib':sysconfig.get_path('stdlib'),"
        "'multiarch':sysconfig.get_config_var('MULTIARCH'),"
        "'version':sys.version.split()[0]}))"
    )
    try:
        info = subprocess.run(
            [str(python), "-I", "-S", "-B", "-c", query],
            capture_output=True, text=True, timeout=3, check=True, env=_CLEAN_ENV,
        )
        metadata = json.loads(info.stdout)
        stdlib = Path(metadata["stdlib"]).resolve()
        multiarch = str(metadata["multiarch"])
        libraries = Path("/usr/lib") / multiarch
        if (not stdlib.is_relative_to("/usr/lib") or not stdlib.is_dir()
                or not re.fullmatch(r"[A-Za-z0-9_-]+", multiarch)
                or not libraries.is_dir() or not Path("/usr/lib64").is_dir()):
            return {"available": False, "reason": "Unsupported system Python/library layout."}
        return {
            "available": True, "bwrap": bwrap, "python": str(python),
            "stdlib": str(stdlib), "libraries": str(libraries),
            "version": str(metadata["version"]),
        }
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        return {"available": False, "reason": f"Cannot inspect system runtime: {type(exc).__name__}."}


def _command(config: dict[str, Any], submission: Path | None = None) -> list[str]:
    args = [
        config["bwrap"], "--die-with-parent", "--new-session", "--unshare-all",
        "--unshare-user", "--disable-userns", "--uid", "65534", "--gid", "65534",
        "--clearenv", "--cap-drop", "ALL", "--dir", "/usr", "--dir", "/usr/bin",
        "--dir", "/usr/lib", "--ro-bind", config["python"], config["python"],
        "--ro-bind", config["stdlib"], config["stdlib"],
        "--ro-bind", config["libraries"], config["libraries"],
        "--ro-bind", "/usr/lib64", "/usr/lib64", "--symlink", "usr/lib", "/lib",
        "--symlink", "usr/lib64", "/lib64", "--proc", "/proc", "--dev", "/dev",
        "--size", str(_TMP_BYTES), "--tmpfs", "/tmp",
    ]
    args += (["--ro-bind", str(submission), "/submission"] if submission
             else ["--dir", "/submission"])
    return args + [
        "--chdir", "/tmp", "--setenv", "PATH", "/usr/bin", "--setenv", "HOME",
        "/nonexistent", "--setenv", "LANG", "C.UTF-8", "--remount-ro", "/dev",
        "--remount-ro", "/proc", "--remount-ro", "/",
    ]


def sandbox_status() -> dict[str, Any]:
    """Actually probe namespaces; installed Bubblewrap alone is insufficient."""
    config = _runtime_config()
    if not config["available"]:
        return config
    try:
        result = subprocess.run(
            _command(config) + ["--", config["python"], "-I", "-S", "-B", "-c", _PROBE],
            capture_output=True, text=True, timeout=5, env=_CLEAN_ENV,
        )
        if result.returncode != 0:
            return {"available": False, "reason": result.stderr.strip()[:500],
                    "version": config["version"]}
        if json.loads(result.stdout).get("version") != config["version"]:
            return {"available": False, "reason": "Sandbox runtime probe mismatch."}
        return config
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return {"available": False, "reason": f"Sandbox probe failed: {type(exc).__name__}."}


def _literal(value: str) -> Any:
    try:
        return json.loads(value)
    except (ValueError, TypeError):
        return ast.literal_eval(value)


def _matches(actual: Any, expected: Any) -> bool:
    if isinstance(actual, bool) or isinstance(expected, bool):
        return type(actual) is type(expected) and actual == expected
    if isinstance(actual, int) and isinstance(expected, int):
        return actual == expected
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        try:
            return math.isfinite(actual) and math.isfinite(expected) and math.isclose(
                actual, expected, rel_tol=1e-6, abs_tol=1e-6,
            )
        except OverflowError:
            return False
    if isinstance(actual, (list, tuple)) and isinstance(expected, (list, tuple)):
        return len(actual) == len(expected) and all(_matches(a, b) for a, b in zip(actual, expected))
    if isinstance(actual, dict) and isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(_matches(actual[k], expected[k]) for k in actual)
    return type(actual) is type(expected) and actual == expected


def _stdout_matches(actual: str, expected: str) -> bool:
    left, right = actual.split(), expected.split()
    if len(left) != len(right):
        return False
    for a, b in zip(left, right):
        if a == b:
            continue
        if re.fullmatch(r"[+-]?\d+", a) and re.fullmatch(r"[+-]?\d+", b):
            if int(a) != int(b):
                return False
        else:
            try:
                if not _matches(float(a), float(b)):
                    return False
            except (ValueError, OverflowError):
                return False
    return True


def _run_case(config: dict[str, Any], submission: Path, mode: str, data: bytes,
              timeout_s: float, memory_mb: int, max_output_bytes: int) -> dict[str, Any]:
    with tempfile.TemporaryFile() as stdin, tempfile.TemporaryFile() as stdout, \
            tempfile.TemporaryFile() as stderr, tempfile.TemporaryFile() as status:
        stdin.write(data)
        stdin.seek(0)
        command = _command(config, submission) + [
            "--json-status-fd", str(status.fileno()), "--", config["python"], "-I", "-S", "-B", "-u",
            "/submission/driver.py", mode, str(max(1, math.ceil(timeout_s))),
            str(memory_mb * 1024 * 1024), str(max_output_bytes),
        ]
        process = subprocess.Popen(
            command, stdin=stdin, stdout=stdout, stderr=stderr, env=_CLEAN_ENV,
            pass_fds=(status.fileno(),), start_new_session=True,
        )
        timed_out = False
        try:
            process.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=2)
        stdout.seek(0)
        stderr.seek(0)
        status.seek(0)
        out = stdout.read(max_output_bytes + 1)
        err = stderr.read(max_output_bytes + 1)
        events = [json.loads(line) for line in status.read(8192).splitlines() if line.strip()]
        started = any("child-pid" in event for event in events)
        exit_code = next((event["exit-code"] for event in events if "exit-code" in event), process.returncode)
        if not started:
            state = "infrastructure_error"
        elif timed_out or exit_code in (128 + signal.SIGXCPU, 128 + signal.SIGKILL):
            state = "timeout"
        elif len(out) >= max_output_bytes or len(err) >= max_output_bytes or exit_code == 128 + signal.SIGXFSZ:
            state = "output_limit"
        elif exit_code != 0:
            state = "memory_limit" if b"MemoryError" in err else "runtime_error"
        else:
            state = "completed"
        return {"status": state, "returncode": exit_code,
                "stdout": out.decode("utf-8", errors="replace"),
                "stderr": err.decode("utf-8", errors="replace")}


def grade_code(prediction: str, test_cases: list[dict[str, Any]], fn_name: str | None = None,
               *, timeout_s: float = 10.0, memory_mb: int = 256,
               max_output_bytes: int = 65536) -> dict[str, Any]:
    """Return binary public pass@1, or ``None`` when grading was unavailable.

    Every public case gets a fresh sandbox/process. Functional inputs contain
    one JSON/Python-literal argument per nonempty line; functions can be module
    level or methods of ``Solution``. Integers compare exactly; floating values
    use 1e-6 absolute/relative tolerance. Standard output ignores whitespace.
    The 10-second default follows the released Search-o1 evaluator's timeout;
    this remains a distinct public-only grader with explicit resource limits.
    No candidate ever runs outside Bubblewrap, including on setup failure.
    """
    result: dict[str, Any] = {
        "public_pass_at_1": None, "status": "invalid_tests", "infrastructure_status": "invalid_tests",
        "scope": "public_tests", "tests_total": len(test_cases) if isinstance(test_cases, list) else 0,
        "tests_passed": 0, "details": [], "sandbox": "bubblewrap", "runtime": None,
        "limits": {"wall_time_s_per_case": timeout_s, "memory_mb": memory_mb,
                   "output_bytes_per_stream": max_output_bytes, "tmp_bytes": _TMP_BYTES,
                   "child_processes": 0, "open_files": 32},
    }
    try:
        if (not isinstance(prediction, str) or not isinstance(test_cases, list)
                or not test_cases or len(test_cases) > _MAX_CASES):
            raise ValueError("Expected Python source and 1–64 public test cases.")
        if (isinstance(timeout_s, bool) or not math.isfinite(timeout_s) or not 0.05 <= timeout_s <= 60
                or isinstance(memory_mb, bool) or not isinstance(memory_mb, int) or not 32 <= memory_mb <= 2048
                or isinstance(max_output_bytes, bool) or not isinstance(max_output_bytes, int)
                or not 256 <= max_output_bytes <= 1024 * 1024):
            raise ValueError("Invalid execution limits.")
        result["limits"].update(cpu_time_s_per_case=max(1, math.ceil(timeout_s)),
                                cpu_hard_time_s_per_case=max(1, math.ceil(timeout_s)) + 1)
        if len(prediction.encode("utf-8")) > _MAX_SOURCE_BYTES:
            raise ValueError("Python source exceeds 1 MiB.")
        cases = []
        for case in test_cases:
            if not isinstance(case, dict) or not isinstance(case.get("input"), str) or not isinstance(case.get("output"), str):
                raise ValueError("Each case needs string input/output fields.")
            mode = case.get("type")
            if mode not in {"stdin", "functional"}:
                raise ValueError("Case type must be stdin or functional.")
            if max(len(case["input"].encode("utf-8")), len(case["output"].encode("utf-8"))) > _MAX_INPUT_BYTES:
                raise ValueError("Case exceeds 1 MiB.")
            if len(case["output"].encode("utf-8")) >= max_output_bytes:
                raise ValueError("Expected output exceeds the configured output limit.")
            if mode == "functional":
                if not isinstance(fn_name, str) or not fn_name.isidentifier():
                    raise ValueError("Functional tests require fn_name.")
                arguments = [_literal(line) for line in case["input"].splitlines() if line.strip()]
                expected = _literal(case["output"])
                data = json.dumps({"arguments": arguments, "fn_name": fn_name}, allow_nan=False).encode("utf-8")
            else:
                expected, data = case["output"], case["input"].encode("utf-8")
            cases.append((mode, data, expected))
    except (ValueError, TypeError, SyntaxError, RecursionError, UnicodeError) as exc:
        result["reason"] = str(exc)
        return result
    if not prediction.strip():
        result.update(status="failed", infrastructure_status="ok", public_pass_at_1=0.0, reason="Missing Python source.")
        return result
    config = sandbox_status()
    result["runtime"] = {"python_version": config.get("version"), "standard_library_only": True}
    if not config["available"]:
        result.update(status="unavailable", infrastructure_status="unavailable", reason=config.get("reason"))
        return result
    try:
        with tempfile.TemporaryDirectory(prefix="search-o1-code-") as directory:
            submission = Path(directory)
            (submission / "candidate.py").write_text(prediction, encoding="utf-8")
            (submission / "driver.py").write_text(_DRIVER, encoding="utf-8")
            for index, (mode, data, expected) in enumerate(cases):
                detail = _run_case(config, submission, mode, data, timeout_s, memory_mb, max_output_bytes)
                state = detail["status"]
                if state == "infrastructure_error":
                    result.update(status="infrastructure_error", infrastructure_status="error", reason=detail["stderr"][:500])
                    return result
                if state == "completed":
                    try:
                        actual = json.loads(detail["stdout"]) if mode == "functional" else detail["stdout"]
                        passed = _matches(actual, expected) if mode == "functional" else _stdout_matches(actual, expected)
                        state = "passed" if passed else "wrong_answer"
                    except (ValueError, RecursionError):
                        state = "invalid_output"
                result["tests_passed"] += state == "passed"
                result["details"].append({"index": index, "type": mode, "status": state,
                                          "returncode": detail["returncode"],
                                          "stdout": detail["stdout"][:1000], "stderr": detail["stderr"][:1000]})
        passed = result["tests_passed"] == len(cases)
        result.update(status="passed" if passed else "failed", infrastructure_status="ok", public_pass_at_1=float(passed))
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        result.update(status="infrastructure_error", infrastructure_status="error", reason=f"Sandbox execution failed: {type(exc).__name__}.")
    return result
