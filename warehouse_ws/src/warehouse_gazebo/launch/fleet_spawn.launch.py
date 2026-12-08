"""Launch Gazebo Classic and spawn an isolated differential-drive robot fleet."""

from pathlib import Path

import yaml

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


MAX_ROBOTS = 20


def _load_spawn_bays():
    config_path = Path(get_package_share_directory('warehouse_gazebo')) / 'config' / 'fleet_spawn_bays.yaml'
    with config_path.open(encoding='utf-8') as config_file:
        bays = yaml.safe_load(config_file)['spawn_bays']
    if len(bays) < MAX_ROBOTS:
        raise RuntimeError(f'{config_path} must define at least {MAX_ROBOTS} spawn bays.')
    if any(not isinstance(bay, list) or len(bay) != 3 for bay in bays):
        raise RuntimeError(f'Each entry in {config_path} must be an [x, y, yaw] list.')
    return bays


def _spawn_fleet(context, *_args, **_kwargs):
    raw_count = LaunchConfiguration('num_robots').perform(context)
    try:
        robot_count = int(raw_count)
    except ValueError as error:
        raise RuntimeError(f'num_robots must be an integer from 1 to {MAX_ROBOTS}; got {raw_count!r}.') from error
    if not 1 <= robot_count <= MAX_ROBOTS:
        raise RuntimeError(f'num_robots must be between 1 and {MAX_ROBOTS}; got {robot_count}.')

    robot_prefix = LaunchConfiguration('robot_prefix').perform(context)
    use_sim_time = LaunchConfiguration('use_sim_time')
    robot_xacro = Path(get_package_share_directory('warehouse_description')) / 'urdf' / 'warehouse_bot.urdf.xacro'
    actions = [LogInfo(msg=f'Spawning {robot_count} isolated warehouse robots.')]

    for index, (x_position, y_position, yaw) in enumerate(_load_spawn_bays()[:robot_count], start=1):
        namespace = f'{robot_prefix}_{index}'
        tf_prefix = f'{namespace}/'
        robot_description = Command([
            FindExecutable(name='xacro'), ' ', str(robot_xacro),
            ' robot_name:=', namespace,
            ' robot_namespace:=', namespace,
            ' tf_prefix:=', tf_prefix,
        ])
        actions.extend([
            Node(
                package='robot_state_publisher',
                executable='robot_state_publisher',
                namespace=namespace,
                name='robot_state_publisher',
                parameters=[{
                    'robot_description': robot_description,
                    'use_sim_time': use_sim_time,
                    'frame_prefix': tf_prefix,
                }],
                output='screen',
            ),
            Node(
                package='gazebo_ros',
                executable='spawn_entity.py',
                name=f'spawn_{namespace}',
                arguments=[
                    '-topic', f'/{namespace}/robot_description',
                    '-entity', namespace,
                    '-robot_namespace', namespace,
                    '-x', str(x_position), '-y', str(y_position), '-Y', str(yaw),
                    # gzserver can take longer than the default 30 s to offer
                    # /spawn_entity (GUI start on a loaded machine); without
                    # this the robots silently never appear.
                    '-timeout', '180',
                ],
                output='screen',
            ),
        ])
    return actions


def generate_launch_description():
    world = LaunchConfiguration('world')
    gui = LaunchConfiguration('gui')
    start_gazebo = LaunchConfiguration('start_gazebo')
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare('gazebo_ros'), 'launch', 'gazebo.launch.py'
        ])),
        launch_arguments={'world': world, 'verbose': 'true', 'gui': gui}.items(),
        condition=IfCondition(start_gazebo),
    )

    return LaunchDescription([
        DeclareLaunchArgument('num_robots', default_value='5', description='Fleet size: 1 through 20.'),
        DeclareLaunchArgument('robot_prefix', default_value='robot', description='Namespace/entity prefix.'),
        DeclareLaunchArgument('use_sim_time', default_value='true', description='Use Gazebo simulation time.'),
        DeclareLaunchArgument('start_gazebo', default_value='true', description='Set false to attach to an existing Gazebo server.'),
        DeclareLaunchArgument('gui', default_value='true', description='Start the Gazebo Classic GUI.'),
        DeclareLaunchArgument('world', default_value=PathJoinSubstitution([
            FindPackageShare('warehouse_gazebo'), 'worlds', 'warehouse.world'
        ])),
        gazebo,
        OpaqueFunction(function=_spawn_fleet),
    ])
