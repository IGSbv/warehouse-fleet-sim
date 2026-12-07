from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch.conditions import IfCondition


def _controllers(context, *_args, **_kwargs):
    count = int(LaunchConfiguration('robot_count').perform(context))
    prefix = LaunchConfiguration('robot_prefix').perform(context)
    return [Node(
        package='warehouse_navigation', executable='navigation_controller',
        namespace=f'{prefix}_{index}', name='navigation_controller', output='screen',
        parameters=[{'robot_id': f'{prefix}_{index}', 'use_sim_time': False,
                     'robot_count': count, 'robot_prefix': prefix}],
        condition=IfCondition(LaunchConfiguration('start_controllers')),
    ) for index in range(1, count + 1)]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('robot_count', default_value='5'),
        DeclareLaunchArgument('robot_prefix', default_value='robot'),
        DeclareLaunchArgument('start_controllers', default_value='true'),
        Node(package='warehouse_navigation', executable='warehouse_map_server', output='screen'),
        Node(package='warehouse_navigation', executable='traffic_coordinator', output='screen', parameters=[{
            'robot_count': LaunchConfiguration('robot_count'),
            'robot_prefix': LaunchConfiguration('robot_prefix'),
            'use_sim_time': False,
        }]),
        OpaqueFunction(function=_controllers),
    ])
