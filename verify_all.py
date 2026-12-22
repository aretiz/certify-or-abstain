#!/usr/bin/env python3
"""Run the exact certificate verifier and compact application checks."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def run(*arguments: str) -> None:
    subprocess.run([sys.executable, *arguments], cwd=ROOT, check=True)


if __name__ == "__main__":
    certificates = sorted(str(path.relative_to(ROOT)) for path in (ROOT / "certs").glob("*.json"))
    witnesses = sorted(str(path.relative_to(ROOT)) for path in (ROOT / "witnesses").glob("*.json"))
    run("code/verify.py", *certificates, *witnesses)
    even_upper = sorted(
        str(path.relative_to(ROOT))
        for order in (2, 4)
        for path in (ROOT / "certs").glob(f"*_r{order}_upper_*.json")
    )
    run("code/verify.py", "--integers", *even_upper)
    run("applications/verify_application_summaries.py")
    run("rebuttal/verify_wc.py")  # worst-case retention certificates (discussion period)
    print("Complete supplementary verification: PASSED")
