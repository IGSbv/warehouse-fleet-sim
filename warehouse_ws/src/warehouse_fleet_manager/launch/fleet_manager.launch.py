from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def _status_simulators(context, *_args, **_kwargs):
    robot_count = int(LaunchConfiguration('robot_count').perform(context))
    robot_prefix = LaunchConfiguration('robot_prefix').perform(context)
    use_sim_time = LaunchConfiguration('use_sim_time')
    return [
        Node(
            package='warehouse_fleet_manager',
            executable='status_simulator',
            namespace=f'{robot_prefix}_{index}',
            name='status_simulator',
            parameters=[{
                'robot_id': f'{robot_prefix}_{index}',
                'use_sim_time': use_sim_time,
            }],
            output='screen',
            condition=IfCondition(LaunchConfiguration('start_status_simulators')),
        )
        for index in range(1, robot_count + 1)
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('robot_count', default_value='5'),
        DeclareLaunchArgument('robot_prefix', default_value='robot'),
        DeclareLaunchArgument('allocator_mode', default_value='hungarian'),
        DeclareLaunchArgument(
            'use_sim_time', default_value='false',
            description='Use /clock when the selected simulator publishes it.',
        ),
        DeclareLaunchArgument(
            'start_status_simulators', default_value='true',
            description='Start simulation-only RobotStatus publishers in each robot namespace.',
        ),
        Node(
            package='warehouse_fleet_manager',
            executable='fleet_manager',
            name='fleet_manager',
            output='screen',
            parameters=[
                PathJoinSubstitution([
                    FindPackageShare('warehouse_fleet_manager'), 'config', 'fleet_manager.yaml'
                ]),
                {
                    'robot_count': LaunchConfiguration('robot_count'),
                    'robot_prefix': LaunchConfiguration('robot_prefix'),
                    'allocator_mode': LaunchConfiguration('allocator_mode'),
                    'use_sim_time': LaunchConfiguration('use_sim_time'),
                },
            ],
        ),
        OpaqueFunction(function=_status_simulators),
    ])
