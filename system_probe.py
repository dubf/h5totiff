"""system_probe.py
===================

Collect diagnostic information about the current machine so you can size the
conversion pipeline defined in :mod:`h5extract`.

The script intentionally favours portability.  It relies exclusively on the
standard library unless the optional `psutil` package is installed, in which case
it will report more detailed CPU and memory statistics.  Use the ``--json`` flag
if you need to feed the output into automated tooling.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import platform
import shutil
import socket
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

try:  # pragma: no cover - optional dependency
    import psutil  # type: ignore
except Exception:  # pragma: no cover
    psutil = None  # type: ignore


def gather_system_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "architecture": platform.machine(),
        "cpu_count_logical": os.cpu_count(),
    }

    if psutil is not None:  # pragma: no branch - depends on runtime
        info.update(
            {
                "cpu_count_physical": psutil.cpu_count(logical=False),
                "memory_total_bytes": psutil.virtual_memory().total,
                "memory_available_bytes": psutil.virtual_memory().available,
                "swap_total_bytes": psutil.swap_memory().total,
            }
        )
    else:
        info.update(_fallback_memory())

    info["disks"] = _collect_disk_usage()
    info["python_dependencies"] = _check_python_packages(
        ["h5py", "tifffile", "numpy", "redis", "rq", "psutil"]
    )

    return info


def _fallback_memory() -> Dict[str, Optional[int]]:
    """Attempt to read memory information without psutil."""

    if platform.system() == "Linux":
        meminfo_path = Path("/proc/meminfo")
        if meminfo_path.exists():
            data: Dict[str, Optional[int]] = {"memory_total_bytes": None, "memory_available_bytes": None}
            with meminfo_path.open() as handle:
                for line in handle:
                    if line.startswith("MemTotal:"):
                        data["memory_total_bytes"] = int(line.split()[1]) * 1024
                    elif line.startswith("MemAvailable:"):
                        data["memory_available_bytes"] = int(line.split()[1]) * 1024
            return data
    return {"memory_total_bytes": None, "memory_available_bytes": None}


def _collect_disk_usage() -> Dict[str, Any]:
    disks: Dict[str, Any] = {}
    for mount in {Path("/"), Path.cwd()}:
        usage = shutil.disk_usage(mount)
        disks[str(mount)] = {
            "total_bytes": usage.total,
            "used_bytes": usage.used,
            "free_bytes": usage.free,
        }
    return disks


def _check_python_packages(packages: list[str]) -> Dict[str, Any]:
    status: Dict[str, Any] = {}
    for name in packages:
        try:
            module = __import__(name)
        except Exception as exc:  # pragma: no cover - depends on environment
            status[name] = {"available": False, "error": str(exc)}
        else:
            status[name] = {
                "available": True,
                "version": getattr(module, "__version__", None),
                "file": getattr(module, "__file__", None),
            }
    return status


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON instead of a human-readable summary",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run a lightweight sequential read benchmark on the HDF5 path provided via --h5",
    )
    parser.add_argument(
        "--h5",
        type=Path,
        help="Optional path to an HDF5 file – used only when --benchmark is enabled.",
    )
    return parser


def run_benchmark(h5_path: Path) -> Dict[str, Any]:
    """Perform a basic sequential read benchmark using the `h5stat` command if available."""

    result: Dict[str, Any] = {"command": None, "returncode": None, "stdout": None, "stderr": None}
    h5stat = shutil.which("h5stat")
    if h5stat is None:
        result["stderr"] = "h5stat binary not found; install HDF5 tools for detailed metrics."
        return result

    cmd = [h5stat, str(h5_path)]
    result["command"] = cmd
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    result["returncode"] = proc.returncode
    result["stdout"] = proc.stdout
    result["stderr"] = proc.stderr
    return result


def pretty_print(info: Dict[str, Any], benchmark: Optional[Dict[str, Any]]) -> None:
    print("System information:")
    for key, value in info.items():
        if isinstance(value, dict):
            print(f"- {key}:")
            for sub_key, sub_value in value.items():
                if isinstance(sub_value, dict):
                    print(f"  - {sub_key}:")
                    for inner_key, inner_value in sub_value.items():
                        print(f"      {inner_key}: {inner_value}")
                else:
                    print(f"  - {sub_key}: {sub_value}")
        else:
            print(f"- {key}: {value}")

    if benchmark is not None:
        print("\nBenchmark:")
        for key, value in benchmark.items():
            print(f"- {key}: {value}")


def main(argv: Optional[list[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    info = gather_system_info()
    benchmark = None
    if args.benchmark and args.h5:
        benchmark = run_benchmark(args.h5)

    if args.json:
        payload = {"system": info, "benchmark": benchmark}
        json.dump(payload, fp=sys.stdout, indent=2, default=str)
        print()
    else:
        pretty_print(info, benchmark)


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    main()
