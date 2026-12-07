"""Narrow diagnostic for Isaac Lab warehouse environment initialization."""

import argparse
import sys
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

try:
    print("DEBUG: importing warehouse environment", flush=True)
    sys.path.insert(0, str(Path(r"C:\IsaacSim_RL\warehouse_rl")))
    from env_cfg import WarehouseNavEnvCfg
    from warehouse_env import WarehouseNavEnv

    print("DEBUG: constructing configuration", flush=True)
    cfg = WarehouseNavEnvCfg()
    cfg.scene.num_envs = 1
    print("DEBUG: constructing environment", flush=True)
    env = WarehouseNavEnv(cfg)
    print("DEBUG: environment constructed", flush=True)
    observation, _ = env.reset()
    print(f"DEBUG: reset complete: {type(observation)}", flush=True)
    env.close()
except BaseException as error:
    print(f"DEBUG: caught {type(error).__name__}: {error}", flush=True)
    traceback.print_exc()
finally:
    app.close()
