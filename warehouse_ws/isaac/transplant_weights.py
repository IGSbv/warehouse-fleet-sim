"""Expand a trained warehouse policy from 41 to 77 observations.

The original 41 input columns are copied exactly.  The 36 appended temporal
LiDAR-delta columns are initialized to exact zeros for both actor and critic,
so the transplanted actor initially produces exactly the same actions as the
source policy when given the corresponding 41-value observation prefix.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from datetime import datetime
from pathlib import Path

import torch


DEFAULT_SOURCE = Path(
    r"C:\IsaacSim_RL\warehouse_rl\recovery_logs\2026-09-14_14-05-59\best_policy.pt"
)
DEFAULT_OUTPUT = Path(r"C:\IsaacSim_RL\warehouse_rl\transplanted_policy.pt")
OLD_OBSERVATION_SIZE = 41
NEW_OBSERVATION_SIZE = 77
DELTA_INPUT_SIZE = NEW_OBSERVATION_SIZE - OLD_OBSERVATION_SIZE
FIRST_LAYER_KEYS = ("actor.0.weight", "critic.0.weight")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def expand_first_layer(weight: torch.Tensor, key: str) -> torch.Tensor:
    if weight.ndim != 2 or weight.shape[1] != OLD_OBSERVATION_SIZE:
        raise RuntimeError(
            f"{key} must have shape [hidden, {OLD_OBSERVATION_SIZE}], got {tuple(weight.shape)}"
        )
    expanded = weight.new_zeros((weight.shape[0], NEW_OBSERVATION_SIZE))
    expanded[:, :OLD_OBSERVATION_SIZE].copy_(weight)
    return expanded


def main() -> Path:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--force", action="store_true", help="Replace an existing output checkpoint."
    )
    args = parser.parse_args()

    source = args.source.resolve()
    output = args.output.resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if output.exists() and not args.force:
        raise FileExistsError(f"Output already exists: {output}; pass --force to replace it")
    if source == output:
        raise ValueError("Source and output checkpoint paths must differ")

    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    if "model_state_dict" not in checkpoint:
        raise KeyError("Checkpoint has no model_state_dict")
    source_state = checkpoint["model_state_dict"]
    missing = [key for key in FIRST_LAYER_KEYS if key not in source_state]
    if missing:
        raise KeyError(f"Checkpoint is missing required first-layer tensors: {missing}")

    transplanted = copy.deepcopy(checkpoint)
    transplanted_state = transplanted["model_state_dict"]
    for key in FIRST_LAYER_KEYS:
        transplanted_state[key] = expand_first_layer(source_state[key], key)

    # Adam moment tensors for the old 41-column layers cannot be loaded into
    # the expanded network.  The continuation intentionally starts with a
    # fresh optimizer while retaining the policy/value-function parameters.
    optimizer_was_removed = transplanted.pop("optimizer_state_dict", None) is not None
    transplanted["transplant_metadata"] = {
        "schema_version": 1,
        "created_at": datetime.now().astimezone().isoformat(),
        "source_checkpoint": str(source),
        "source_checkpoint_sha256": sha256(source),
        "old_observation_size": OLD_OBSERVATION_SIZE,
        "new_observation_size": NEW_OBSERVATION_SIZE,
        "new_feature_layout": "lidar_delta_36=(current_scan-previous_scan)/6.0",
        "expanded_layers": list(FIRST_LAYER_KEYS),
        "new_columns_initialization": "exact_zero",
        "optimizer_state_removed": optimizer_was_removed,
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    torch.save(transplanted, temporary)
    temporary.replace(output)

    # Reload from disk and prove both invariants rather than trusting the
    # in-memory object that was just written.
    verified = torch.load(output, map_location="cpu", weights_only=False)
    for key in FIRST_LAYER_KEYS:
        old_weight = source_state[key]
        new_weight = verified["model_state_dict"][key]
        if tuple(new_weight.shape) != (old_weight.shape[0], NEW_OBSERVATION_SIZE):
            raise RuntimeError(f"Unexpected transplanted shape for {key}: {tuple(new_weight.shape)}")
        if not torch.equal(new_weight[:, :OLD_OBSERVATION_SIZE], old_weight):
            raise RuntimeError(f"Original columns changed during transplant: {key}")
        if torch.count_nonzero(new_weight[:, OLD_OBSERVATION_SIZE:]).item() != 0:
            raise RuntimeError(f"New temporal columns are not exact zero: {key}")

    report = {
        **verified["transplant_metadata"],
        "output_checkpoint": str(output),
        "output_checkpoint_sha256": sha256(output),
        "verification": "PASS",
    }
    report_path = output.with_suffix(".transplant.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    print(f"SUCCESS: transplanted checkpoint written to {output}", flush=True)
    return output


if __name__ == "__main__":
    main()
