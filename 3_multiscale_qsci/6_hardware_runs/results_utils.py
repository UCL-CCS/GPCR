"""Shared results-saving helper, used by the pipeline scripts that submit to
real hardware so their output format stays consistent."""
import json
import os
from datetime import datetime


def _json_default(obj):
    """Handles numpy types (e.g. float32 from mitigation results, or full
    ndarrays such as REM's per-qubit confusion matrices), which plain
    json.dump doesn't know how to serialize."""
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if hasattr(obj, "item"):
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def save_results(results_dir: str, label: str, payload: dict) -> str:
    os.makedirs(results_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    path = os.path.join(results_dir, f"{label}_{stamp}.json")
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, default=_json_default)
    return path
