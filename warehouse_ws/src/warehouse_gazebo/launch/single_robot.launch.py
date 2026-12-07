from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    world = LaunchConfiguration('world')
    robot_name = LaunchConfiguration('robot_name')
    x_position = LaunchConfiguration('x')
    y_position = LaunchConfiguration('y')
    yaw = LaunchConfiguration('yaw')
    robot_namespace = LaunchConfiguration('robot_namespace')
    tf_prefix = LaunchConfiguration('tf_prefix')
    gui = LaunchConfiguration('gui')

    description_file = PathJoinSubstitution([
        FindPackageShare('warehouse_description'), 'urdf', 'warehouse_bot.urdf.xacro'
    ])
    robot_description = Command([
        'xacro ', description_file,
        ' robot_name:=', robot_name,
        ' robot_namespace:=', robot_namespace,
        ' tf_prefix:=', tf_prefix,
    ])
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution([
            FindPackageShare('gazebo_ros'), 'launch', 'gazebo.launch.py'
        ])),
        launch_arguments={'world': world, 'verbose': 'true', 'gui': gui}.items(),
    )
    state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        namespace=robot_namespace,
        parameters=[{
            'robot_description': robot_description,
            'use_sim_time': True,
            'frame_prefix': tf_prefix,
        }],
        output='screen',
    )
    spawn_robot = Node(
        package='gazebo_ros',
        executable='spawn_entity.py',
        arguments=['-topic', 'robot_description', '-entity', robot_name,
                   '-robot_namespace', robot_namespace,
                   '-x', x_position, '-y', y_position, '-Y', yaw],
        output='screen',
    )

    return LaunchDescription([
        DeclareLaunchArgument('world', default_value=PathJoinSubstitution([
            FindPackageShare('warehouse_gazebo'), 'worlds', 'warehouse.world'
        ])),
        DeclareLaunchArgument('robot_name', default_value='warehouse_bot'),
        DeclareLaunchArgument('robot_namespace', default_value=''),
        DeclareLaunchArgument('tf_prefix', default_value=''),
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('x', default_value='-5.5'),
        DeclareLaunchArgument('y', default_value='-3.5'),
        DeclareLaunchArgument('yaw', default_value='0.0'),
        gazebo,
        state_publisher,
        spawn_robot,
    ])
