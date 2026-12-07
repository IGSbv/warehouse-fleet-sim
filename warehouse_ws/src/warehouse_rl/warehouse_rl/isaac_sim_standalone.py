"""Isaac Sim standalone scene bootstrap sharing the PPO task definition.

Launch this with Isaac Sim's bundled Python, not the system interpreter.
The kinematic environment remains available for CI and fast PPO smoke tests.
"""

from __future__ import annotations

import argparse

from .environment import EnvironmentConfig, KinematicWarehouseEnv, observation_size


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--steps', type=int, default=240)
    args = parser.parse_args()
    try:
        from isaacsim import SimulationApp
    except ModuleNotFoundError as error:
        raise RuntimeError(
            'Isaac Sim is not installed in this interpreter. Run this script with the '
            'Isaac Sim bundled Python after installing a WSL2-compatible Isaac Sim release.'
        ) from error

    simulation_app = SimulationApp({'headless': args.headless})
    try:
        # These imports intentionally happen after SimulationApp construction.
        from isaacsim.core.api import World
        from isaacsim.core.api.objects import DynamicCuboid

        world = World(stage_units_in_meters=1.0)
        world.scene.add_default_ground_plane()
        # Geometry mirrors the lightweight environment's obstacle semantics.
        world.scene.add(DynamicCuboid('/World/dynamic_obstacle', 'dynamic_obstacle',
                                      position=[0.0, -3.7, 0.25], scale=[0.5, 0.5, 0.5]))
        world.reset()
        task = KinematicWarehouseEnv(EnvironmentConfig())
        observation, _info = task.reset()
        print(f'Isaac scene ready; RL observation dimension={observation_size(task.config)}')
        for _step in range(args.steps):
            # Replace this baseline action with a trained PPO policy during training.
            observation, _reward, terminated, truncated, _info = task.step([0.15, 0.0])
            world.step(render=not args.headless)
            if terminated or truncated:
                observation, _info = task.reset()
    finally:
        simulation_app.close()


if __name__ == '__main__':
    main()
