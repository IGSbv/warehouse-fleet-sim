from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    robot_name = LaunchConfiguration('robot_name')
    robot_description = Command([
        'xacro ',
        PathJoinSubstitution([FindPackageShare('warehouse_description'), 'urdf', 'warehouse_bot.urdf.xacro']),
        ' robot_name:=', robot_name,
    ])

    return LaunchDescription([
        DeclareLaunchArgument('robot_name', default_value='warehouse_bot'),
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            parameters=[{'robot_description': robot_description, 'use_sim_time': False}],
            output='screen',
        ),
    ])
