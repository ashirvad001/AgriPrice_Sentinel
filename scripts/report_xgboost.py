"""Summarize only measured candidate runs. No hard-coded pass flags or baseline scores."""
import json
from pathlib import Path


if __name__ == "__main__":
    path = Path("data/models/candidates/optimization")
    for name in ("task4_best_models", "task5_leakage_audit"):
        print(json.dumps(json.loads((path / f"{name}.json").read_bytes()), indent=2))
