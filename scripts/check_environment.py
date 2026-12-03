"""Report dependency errors and the explicitly scoped upstream Decord tag defect."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys


def check() -> dict:
    result = subprocess.run(
        [sys.executable, "-m", "pip", "check"], text=True, capture_output=True,
    )
    messages = [line.strip() for line in (result.stdout + result.stderr).splitlines() if line.strip()]
    known = "decord 0.6.0 is not supported on this platform"
    if result.returncode == 0:
        return {"status": "passed", "pip_check_exit": 0, "messages": messages}
    if result.returncode == 1 and messages == [known]:
        import decord
        distribution = importlib.metadata.distribution("decord")
        binaries = [str(path) for path in distribution.files or []
                    if str(path).endswith((".so", ".pyd"))]
        if decord.__version__ != "0.6.0" or binaries != ["decord/libdecord.so"]:
            raise RuntimeError("Unexpected Decord installation; review compatibility")
        return {
            "status": "passed_with_recorded_packaging_warning",
            "pip_check_exit": 1, "messages": messages,
            "decord_import": "passed",
            "warning": "Legacy cp36 wheel metadata on a ctypes-loaded shared library",
            "scope": "Tracking only; video decoding still requires a separate real-clip check",
            "upstream_issue": "https://github.com/dmlc/decord/issues/366",
        }
    raise RuntimeError("Environment dependency check failed:\n" + "\n".join(messages))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = check()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
