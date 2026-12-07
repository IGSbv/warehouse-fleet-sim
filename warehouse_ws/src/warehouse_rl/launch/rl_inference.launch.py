from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _nodes(context, *_args, **_kwargs):
    count = int(LaunchConfiguration('robot_count').perform(context))
    prefix = LaunchConfiguration('robot_prefix').perform(context)
    model_path = LaunchConfiguration('model_path').perform(context)
    provider = LaunchConfiguration('provider').perform(context)
    shield_parameters = {
        'stop_distance': float(LaunchConfiguration('shield_stop_distance').perform(context)),
        'slow_distance': float(LaunchConfiguration('shield_slow_distance').perform(context)),
        'safety_turn_speed': float(LaunchConfiguration('shield_turn_speed').perform(context)),
        'robot_radius': float(LaunchConfiguration('shield_robot_radius').perform(context)),
        'collision_envelope_margin': float(
            LaunchConfiguration('shield_collision_envelope_margin').perform(context)),
        'enable_ttc': LaunchConfiguration('shield_enable_ttc').perform(context).lower()
        in ('1', 'true', 'yes', 'on'),
        'ttc_threshold': float(LaunchConfiguration('shield_ttc_threshold').perform(context)),
        'min_closing_speed': float(
            LaunchConfiguration('shield_min_closing_speed').perform(context)),
        'max_plausible_speed': float(
            LaunchConfiguration('shield_max_plausible_speed').perform(context)),
        'history_length': int(LaunchConfiguration('shield_history_length').perform(context)),
    }
    return [Node(
        package='warehouse_rl', executable='onnx_policy_node',
        namespace=f'{prefix}_{index}', name='onnx_policy_node', output='screen',
        parameters=[{
            'robot_id': f'{prefix}_{index}',
            'model_path': model_path,
            'provider': provider,
            'require_validation': True,
            'robot_count': count,
            'robot_prefix': prefix,
            'use_sim_time': False,
            **shield_parameters,
        }],
    ) for index in range(1, count + 1)]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('robot_count', default_value='1'),
        DeclareLaunchArgument('robot_prefix', default_value='robot'),
        DeclareLaunchArgument('model_path', description='Absolute path to warehouse_policy.onnx'),
        DeclareLaunchArgument('provider', default_value='cpu', description='cpu or cuda'),
        DeclareLaunchArgument('shield_stop_distance', default_value='0.42'),
        DeclareLaunchArgument('shield_slow_distance', default_value='0.85'),
        DeclareLaunchArgument('shield_turn_speed', default_value='0.65'),
        DeclareLaunchArgument('shield_robot_radius', default_value='0.29'),
        DeclareLaunchArgument('shield_collision_envelope_margin', default_value='0.10'),
        DeclareLaunchArgument('shield_enable_ttc', default_value='false'),
        DeclareLaunchArgument('shield_ttc_threshold', default_value='0.80'),
        DeclareLaunchArgument('shield_min_closing_speed', default_value='0.05'),
        DeclareLaunchArgument('shield_max_plausible_speed', default_value='3.0'),
        DeclareLaunchArgument('shield_history_length', default_value='3'),
        OpaqueFunction(function=_nodes),
    ])
