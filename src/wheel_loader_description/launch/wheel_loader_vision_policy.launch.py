"""ROS 2 launch file for Stage 3C pure-CPU visual scoop policy closed-loop deployment."""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory("wheel_loader_description")
    default_params = os.path.join(pkg_share, "config", "vision_scoop_policy.yaml")
    gazebo_launch = os.path.join(
        pkg_share, "launch", "wheel_loader_gazebo.launch.py"
    )

    use_sim_time = LaunchConfiguration("use_sim_time")
    auto_start = LaunchConfiguration("auto_start")
    act_socket_path = LaunchConfiguration("act_socket_path")
    params_file = LaunchConfiguration("params_file")
    include_gazebo_headless = LaunchConfiguration("include_gazebo_headless")
    launch_policy_server = LaunchConfiguration("launch_policy_server")
    act_python = LaunchConfiguration("act_python")
    server_script = LaunchConfiguration("server_script")
    training_report = LaunchConfiguration("training_report")
    server_report = LaunchConfiguration("server_report")
    server_threads = LaunchConfiguration("server_threads")

    gazebo_include = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(gazebo_launch),
        launch_arguments={"gui": "false"}.items(),
        condition=IfCondition(include_gazebo_headless),
    )

    policy_server = ExecuteProcess(
        condition=IfCondition(launch_policy_server),
        cmd=[
            act_python,
            server_script,
            "--training-report",
            training_report,
            "--socket",
            act_socket_path,
            "--report",
            server_report,
            "--threads",
            server_threads,
        ],
        output="screen",
    )

    policy_node = Node(
        package="wheel_loader_description",
        executable="vision_scoop_policy_node.py",
        name="vision_scoop_policy_node",
        output="screen",
        parameters=[
            params_file,
            {
                "use_sim_time": use_sim_time,
                "auto_start": auto_start,
                "act_socket_path": act_socket_path,
            },
        ],
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument("use_sim_time", default_value="true"),
            DeclareLaunchArgument("auto_start", default_value="false"),
            DeclareLaunchArgument(
                "act_socket_path",
                default_value="/tmp/wheel_loader_two_scoop_act_ros2.sock",
            ),
            DeclareLaunchArgument("params_file", default_value=default_params),
            DeclareLaunchArgument("include_gazebo_headless", default_value="false"),
            DeclareLaunchArgument("launch_policy_server", default_value="false"),
            DeclareLaunchArgument("act_python", default_value="python3"),
            DeclareLaunchArgument(
                "server_script",
                default_value="isaaclab/scripts/serve_two_scoop_act.py",
            ),
            DeclareLaunchArgument("training_report", default_value=""),
            DeclareLaunchArgument(
                "server_report",
                default_value="/tmp/wheel_loader_ros2_act_server_report.json",
            ),
            DeclareLaunchArgument("server_threads", default_value="4"),
            gazebo_include,
            policy_server,
            policy_node,
        ]
    )
