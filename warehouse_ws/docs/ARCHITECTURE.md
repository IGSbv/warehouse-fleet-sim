# Architecture

## Deployment topology

```text
Windows host                              WSL2 / Ubuntu 22.04
┌─────────────────────────────┐           ┌──────────────────────────────────┐
│ Isaac Sim 5.1 + Isaac Lab   │  ONNX     │ ROS 2 Humble                    │
│ physical wheel PPO training ├──────────►│ validated ONNX local controller │
│ batched policy evaluation   │           │ A* + traffic + safety watchdog  │
└─────────────────────────────┘           └───────────────┬──────────────────┘
                                                          │ cmd_vel
                                                ┌─────────▼─────────┐
                                                │ Gazebo fleet AMRs │
                                                └───────────────────┘
```

Training remains native on Windows to use CUDA directly. Runtime inference is
small enough to use the ONNX Runtime CPU provider in WSL by default; this avoids
making robot control depend on CUDA shared-library availability.

## Shared geometry contract

`tools/warehouse_layout.py` is the source of truth for scene dimensions.
`tools/generate_warehouse_assets.py` produces Gazebo SDF and a scene URDF, while
`tools/create_isaac_warehouse_scene.py` authors and verifies USD bounds. The
robot source of truth is `warehouse_description/urdf/warehouse_bot.urdf.xacro`.

Physics collision geometry is intentionally small and explicit:

- one box for the chassis;
- two cylinders for driven wheels;
- two low-friction spheres for caster contacts;
- one cylinder for the LiDAR enclosure;
- one box per rack row and four perimeter-wall boxes in the scene.

Decorative racks, parcels, lane paint, bays, and robot trim never collide.

## Policy contract

The policy input contains 41 `float32` values in this exact order:

| Slice | Values | Normalization |
|---|---:|---|
| Goal in robot frame | 2 | divide by 6 m |
| 360° LiDAR | 36 | 10° bins, divide by 6 m |
| Linear and yaw velocity | 2 | divide by configured maxima |
| Battery | 1 | 0–1 |

The two actor outputs are clipped to `[-1, 1]`. Output zero maps to half forward
speed, output `-1` maps to zero forward speed, and yaw maps symmetrically to
`±1.5 rad/s`. Isaac converts these commands to left/right wheel targets using
the 0.075 m radius and 0.42 m track. ROS applies the same scaling.

## Runtime defense layers

1. A* produces collision-free short waypoints around static rack proxies.
2. The learned local policy reacts to LiDAR and moving obstacles.
3. A policy-independent LiDAR guard limits or stops forward motion.
4. Traffic permission can inhibit each namespaced controller.
5. Stale odometry or LiDAR causes a zero command.
6. Non-finite policy inputs or outputs cause a zero command.
7. Model SHA-256 and observation/action dimensions must match a PASS report.

These are software risk controls, not functional-safety certification.
