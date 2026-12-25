"""Run everything: tests, reproduction, batch comparison, analysis. Finished chunks in results/chunks are reused."""

import subprocess
import sys
from pathlib import Path

for step in (["-m", "pytest", "-q", "test_pilot.py"], ["run.py", "repro"], ["run.py", "batch"], ["analyse.py"]):
    subprocess.run([sys.executable, "-W", "ignore", *step], cwd=Path(__file__).resolve().parent, check=True)
