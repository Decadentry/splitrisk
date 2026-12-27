"""E1: summary-level checks of the published nomogram -> results/paper.json."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from splitrisk.report import paper_report  # noqa: E402

out = Path(__file__).resolve().parents[1] / "results" / "paper.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(paper_report(), indent=1))
print("wrote", out)
