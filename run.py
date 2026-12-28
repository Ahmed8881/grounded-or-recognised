"""Reproduce everything: download, score, analyse. Finished scores in results/ are kept and reused.

    python run.py            use the saved scores where they exist
    python run.py --fresh    delete the saved scores first and compute them again
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
if "--fresh" in sys.argv:
    for path in (HERE / "results").glob("scores_*.jsonl"):
        path.unlink()
# Each step is its own process, so only one model is ever in memory.
for step in (["score.py", "baselines"], ["score.py", "hhem"], ["score.py", "lettuce"], ["analyze.py"]):
    subprocess.run([sys.executable, *step], cwd=HERE, check=True)
