"""Isaac Lab configuration for 2-D LiDAR dynamic-obstacle avoidance."""

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sensors.ray_caster import MultiMeshRayCasterCfg, patterns
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg

from robot_cfg import WAREHOUSE_BOT_CFG


PROJECT_ROOT = Path(__file__).resolve().parent
WAREHOUSE_SCENE_USD = PROJECT_ROOT / "assets" / "warehouse_scene.usd"


@configclass
class WarehouseNavEnvCfg(DirectRLEnvCfg):
    """77-value observation: base state(41) followed by 36 LiDAR deltas."""

    decimation = 2
    episode_length_s = 30.0
    action_space = 2
    observation_space = 77
    state_space = 0
    sim: SimulationCfg = SimulationCfg(
        dt=1.0 / 60.0,
        render_interval=decimation,
        device="cuda:0",
        # Gazebo's <mu> tags are not represented in the imported USD.  Make
        # the default PhysX contact material explicitly traction-capable.
        physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=1.0,
            dynamic_friction=1.0,
            friction_combine_mode="average",
        ),
    )
    # MultiMeshRayCaster discovers each aisle through the USD stage.  Fabric
    # clones are invisible to that discovery pass, so use regular USD cloning.
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=64, env_spacing=16.0, replicate_physics=True, clone_in_fabric=False
    )
    robot = WAREHOUSE_BOT_CFG

    wheel_radius = 0.075
    wheel_track = 0.42
    max_linear_speed = 0.45
    max_angular_speed = 1.50
    lidar_max_range = 6.0
    goal_tolerance = 0.20
    robot_radius = 0.29
    battery_drain_per_step = 0.00015
    # The static shelves are centered at y=-2.7, 0.0, and 2.7.  These are
    # the two clear, collision-free aisle centres between them.
    aisle_centres = (-1.35, 1.35)
    aisle_half_width = 0.72
    obstacle_probability = 0.0

    # Reward and termination contract.  Values are expressed per policy
    # control step (30 Hz with the simulation settings above).  The scales are
    # deliberately balanced so standing still for an entire episode is worse
    # than making carefully controlled forward progress, while a collision is
    # still an unambiguously terminal failure.
    progress_reward_scale = 20.0
    heading_reward_scale = 0.04
    time_penalty = -0.010
    success_reward = 60.0
    collision_penalty = -45.0
    timeout_penalty = -5.0
    unsafe_forward_penalty_scale = 4.0

    # Smooth LiDAR proximity shaping.  The inverse-distance barrier is shifted
    # by its value at the boundary, so it enters at zero instead of creating
    # another discontinuous reward cliff.
    proximity_danger_distance = 1.0
    proximity_penalty_scale = 2.0
    proximity_epsilon = 0.10

    # Freeze prevention: penalize a robot that has a clear route but is not
    # translating.  The gate prevents penalising a deliberate safety stop
    # while an obstacle is inside the immediate braking zone.
    standstill_speed_threshold = 0.055
    standstill_clearance_threshold = 0.75
    standstill_penalty_scale = 0.045

    # Spin prevention: sustained yaw with negligible translation is penalised
    # increasingly after a short grace period.  A normal moving turn remains
    # valid; only the turn-in-place loophole is targeted.
    spin_angular_speed_threshold = 0.55
    spin_grace_steps = 8
    spin_penalty_scale = 0.035

    # An obstacle may justify a short stop, but not waiting for the remaining
    # episode.  After this grace interval a blocked, stationary robot receives
    # a growing cost that makes a timeout no more attractive than learning the
    # demonstrated detour.
    obstacle_wait_grace_steps = 15
    obstacle_stall_penalty_scale = 0.040

    # The privileged teacher is training-only and never part of the 77-value
    # actor observation.  It supplies a small stabilising demonstration term;
    # goal progress remains the dominant source of reward.
    teacher_action_reward_scale = 0.08
    teacher_obstacle_action_reward_scale = 0.40
    # The teacher abandons its nominal waypoint when a frontal return enters
    # this zone and follows a LiDAR-derived repulsive steering vector.  At the
    # hard-brake distance, zero forward velocity is an explicitly valid action.
    # ±35 degrees excludes parallel aisle racks from the evasion trigger while
    # retaining seven forward-facing 10-degree LiDAR rays.
    teacher_front_cone_half_angle = 0.6108652382  # 35 degrees
    teacher_evasion_distance = 1.50
    teacher_hard_brake_distance = 0.70
    teacher_centered_evasion_angular_fraction = 0.65
    teacher_repulsive_angular_gain = 6.0
    teacher_stop_linear_action = -1.0

    # Horizontal 360-degree planar LiDAR.  Targets include the static warehouse
    # collision mesh and cloned dynamic obstacles; moving mesh transforms are tracked.
    lidar = MultiMeshRayCasterCfg(
        # The URDF importer retains base_link under the articulation's
        # base_footprint root after fixed-joint consolidation.
        prim_path="/World/envs/env_.*/Robot/base_footprint/base_link",
        offset=MultiMeshRayCasterCfg.OffsetCfg(pos=(0.12, 0.0, 0.23)),
        ray_alignment="yaw",
        pattern_cfg=patterns.LidarPatternCfg(
            channels=1,
            vertical_fov_range=(0.0, 0.0),
            horizontal_fov_range=(-180.0, 180.0),
            horizontal_res=10.0,
        ),
        mesh_prim_paths=[
            MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr="/World/envs/env_.*/Warehouse/(Rack_.*_Collision|EndWall_.*|SideWall_.*)", track_mesh_transforms=False
            ),
            MultiMeshRayCasterCfg.RaycastTargetCfg(
                prim_expr="/World/envs/env_.*/DynamicObstacle", track_mesh_transforms=True
            ),
        ],
        max_distance=lidar_max_range,
        debug_vis=False,
    )


@configclass
class WarehousePPORunnerCfg(RslRlOnPolicyRunnerCfg):
    obs_groups = {"policy": ["policy"], "critic": ["policy"]}
    num_steps_per_env = 24
    max_iterations = 1500
    save_interval = 100
    experiment_name = "warehouse_dynamic_avoidance"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.45,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[256, 128, 64],
        critic_hidden_dims=[256, 128, 64],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.001,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=2.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
