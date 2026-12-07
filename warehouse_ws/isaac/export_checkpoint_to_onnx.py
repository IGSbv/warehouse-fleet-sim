"""CPU-only ONNX export for the fixed warehouse PPO actor architecture.

This is intentionally separate from Isaac Sim.  The training process invokes
it after saving a checkpoint, before Kit terminates the parent process.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


class WarehouseActor(torch.nn.Sequential):
    def __init__(self, observation_size: int) -> None:
        super().__init__(
            torch.nn.Linear(observation_size, 256),
            torch.nn.ELU(),
            torch.nn.Linear(256, 128),
            torch.nn.ELU(),
            torch.nn.Linear(128, 64),
            torch.nn.ELU(),
            torch.nn.Linear(64, 2),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a warehouse PPO checkpoint to ONNX.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    actor_state = {
        key.removeprefix("actor."): value
        for key, value in checkpoint["model_state_dict"].items()
        if key.startswith("actor.")
    }
    observation_size = int(actor_state["0.weight"].shape[1])
    if observation_size != 77:
        raise RuntimeError(
            f"Refusing to export obsolete policy contract: expected 77 inputs, got {observation_size}"
        )
    actor = WarehouseActor(observation_size).eval()
    actor.load_state_dict(actor_state, strict=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        actor,
        torch.zeros(1, observation_size, dtype=torch.float32),
        str(args.output),
        input_names=["obs"],
        output_names=["actions"],
        dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}},
        opset_version=18,
    )
    import onnx
    model = onnx.load(str(args.output))
    onnx.checker.check_model(model)
    print(f"ONNX policy exported: {args.output}", flush=True)


if __name__ == "__main__":
    main()
