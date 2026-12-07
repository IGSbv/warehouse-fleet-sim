"""Export a PPO checkpoint into a single-input, single-output ONNX policy."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .environment import EnvironmentConfig, observation_size
from .policy import ActorCritic, DeterministicPolicy


def export(checkpoint_path: Path, output_path: Path) -> Path:
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    config = EnvironmentConfig(**checkpoint.get('environment_config', {}))
    model = ActorCritic(int(checkpoint.get('observation_dim', observation_size(config))))
    model.load_state_dict(checkpoint['model_state_dict'])
    policy = DeterministicPolicy(model.eval(), config.max_linear_speed, config.max_angular_speed).eval()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        torch.onnx.export(policy, torch.zeros(1, observation_size(config)), output_path,
                          input_names=['observation'], output_names=['action'], opset_version=17,
                          dynamic_axes={'observation': {0: 'batch'}, 'action': {0: 'batch'}})
    except ModuleNotFoundError as error:
        raise RuntimeError(
            'ONNX export requires `python3 -m pip install onnx onnxscript`.'
        ) from error
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--output', type=Path, default=Path('artifacts/warehouse_policy.onnx'))
    args = parser.parse_args()
    print(f'Exported ONNX policy: {export(args.checkpoint, args.output)}')


if __name__ == '__main__':
    main()
