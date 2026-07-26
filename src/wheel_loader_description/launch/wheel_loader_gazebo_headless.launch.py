import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import ExecuteProcess, TimerAction
from launch_ros.actions import Node
import xacro


def generate_launch_description():
    pkg_path = get_package_share_directory('wheel_loader_description')

    # 环境变量
    ros_humble_lib = '/opt/ros/humble/lib'
    plugin_path = ros_humble_lib + ':' + os.environ.get('IGN_GAZEBO_SYSTEM_PLUGIN_PATH', '')
    os.environ['IGN_GAZEBO_SYSTEM_PLUGIN_PATH'] = plugin_path
    resource_path = os.path.join(pkg_path, 'urdf') + ':' + os.environ.get('IGN_GAZEBO_RESOURCE_PATH', '')
    os.environ['IGN_GAZEBO_RESOURCE_PATH'] = resource_path

    # URDF/Xacro
    xacro_file = os.path.join(pkg_path, 'urdf', 'wheel_loader.urdf.xacro')
    controller_config = os.path.join(pkg_path, 'config', 'wheel_loader_controllers.yaml')
    doc = xacro.process_file(xacro_file, mappings={'controller_config': controller_config})
    robot_desc = doc.toxml()

    # Gazebo (headless + GUI 分离)
    # -s: headless server
    # -g: GUI client（可选，不影响仿真运行）
    gazebo_server = ExecuteProcess(
        cmd=['ign', 'gazebo', '-s', '-r', '-v', '2', 'empty.sdf'],
        output='screen'
    )

    # Robot State Publisher
    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[{'robot_description': robot_desc, 'use_sim_time': True}]
    )

    # 在 Gazebo 中生成机器人
    spawn_robot = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=['-name', 'wheel_loader', '-topic', 'robot_description', '-x', '0.0', '-y', '0.0', '-z', '1.0'],
        output='screen',
        parameters=[{'use_sim_time': True}]
    )

    # ros_gz_bridge
    ros_gz_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=[
            '/lidar@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
            '/lidar/points@sensor_msgs/msg/PointCloud2[gz.msgs.PointCloudPacked',
            '/camera@sensor_msgs/msg/Image[gz.msgs.Image',
            '/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo',
            '/imu@sensor_msgs/msg/Imu[gz.msgs.IMU',
            '/gps@sensor_msgs/msg/NavSatFix[gz.msgs.NavSat',
            '/model/wheel_loader/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry',
            '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
        ],
        output='screen',
        parameters=[{'use_sim_time': True}]
    )

    # 铰接点状态发布
    wheel_loader_state_publisher = Node(
        package='wheel_loader_description',
        executable='wheel_loader_state_publisher',
        name='wheel_loader_state_publisher',
        output='screen',
        parameters=[{'use_sim_time': True}]
    )

    # 控制器加载（顺序：等待 robot 生成后 3s 再加载）
    load_joint_state = ExecuteProcess(
        cmd=['ros2', 'control', 'load_controller', '--set-state', 'active', 'joint_state_broadcaster'],
        output='screen'
    )
    load_wheel = ExecuteProcess(
        cmd=['ros2', 'control', 'load_controller', '--set-state', 'active', 'wheel_velocity_controller'],
        output='screen'
    )
    load_articulation = ExecuteProcess(
        cmd=['ros2', 'control', 'load_controller', '--set-state', 'active', 'articulation_position_controller'],
        output='screen'
    )
    load_boom = ExecuteProcess(
        cmd=['ros2', 'control', 'load_controller', '--set-state', 'active', 'boom_position_controller'],
        output='screen'
    )
    load_bucket = ExecuteProcess(
        cmd=['ros2', 'control', 'load_controller', '--set-state', 'active', 'bucket_position_controller'],
        output='screen'
    )

    return LaunchDescription([
        gazebo_server,
        robot_state_publisher,
        spawn_robot,

        # 延迟启动桥接和控制器
        TimerAction(period=3.0, actions=[ros_gz_bridge]),
        TimerAction(period=4.0, actions=[wheel_loader_state_publisher]),
        TimerAction(period=5.0, actions=[load_joint_state]),
        TimerAction(period=6.0, actions=[load_wheel]),
        TimerAction(period=7.0, actions=[load_articulation]),
        TimerAction(period=8.0, actions=[load_boom]),
        TimerAction(period=9.0, actions=[load_bucket]),
    ])
