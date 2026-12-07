"""Isaac Lab asset configuration for the converted warehouse differential-drive robot.

Run this module only after Isaac Lab's AppLauncher has created SimulationApp.
"""

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg


PROJECT_ROOT = Path(__file__).resolve().parent
ROBOT_USD_PATH = PROJECT_ROOT / "assets" / "warehouse_bot.usd"

WAREHOUSE_BOT_CFG = ArticulationCfg(
    prim_path="/World/envs/env_.*/Robot",
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(ROBOT_USD_PATH),
        activate_contact_sensors=True,
        collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.005, rest_offset=0.0),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_depenetration_velocity=3.0,
            linear_damping=0.0,
            angular_damping=0.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=16,
            solver_velocity_iteration_count=2,
        ),
    ),
    # The footprint is the ground-contact frame. A 20 mm lift allows settling
    # under gravity without initial penetration; it does not hold the robot up.
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.02)),
    actuators={
        "wheel_velocity": ImplicitActuatorCfg(
            joint_names_expr=["left_wheel_joint", "right_wheel_joint"],
            effort_limit_sim=20.0,
            velocity_limit_sim=30.0,
            stiffness=0.0,
            damping=5.0,
        ),
    },
)
