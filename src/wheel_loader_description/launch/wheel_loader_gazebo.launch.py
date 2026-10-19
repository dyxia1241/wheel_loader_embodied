import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import ExecuteProcess, DeclareLaunchArgument, OpaqueFunction, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import xacro


def launch_setup(context, *args, **kwargs):
    pkg_path = get_package_share_directory('wheel_loader_description')

    gui_value = LaunchConfiguration('gui').perform(context).lower()
    use_gui = gui_value == 'true'
    disable_shm_value = LaunchConfiguration('disable_shm').perform(context).lower()
    disable_shm = disable_shm_value == 'true'

    os.environ['ROS2CLI_DISABLE_DAEMON'] = '1'
    os.environ['ROS_DOMAIN_ID'] = '0'
    os.environ['RMW_IMPLEMENTATION'] = 'rmw_fastrtps_cpp'

    ros_humble_lib = '/opt/ros/humble/lib'
    plugin_path = ros_humble_lib + ':' + os.environ.get('IGN_GAZEBO_SYSTEM_PLUGIN_PATH', '')
    os.environ['IGN_GAZEBO_SYSTEM_PLUGIN_PATH'] = plugin_path
    resource_path = os.path.join(pkg_path, 'urdf') + ':' + os.path.join(pkg_path, 'worlds') + ':' + os.environ.get('IGN_GAZEBO_RESOURCE_PATH', '')
    os.environ['IGN_GAZEBO_RESOURCE_PATH'] = resource_path

    fastdds_config = os.path.join(pkg_path, 'config', 'fastdds_no_shm.xml')
    if disable_shm and os.path.exists(fastdds_config):
        os.environ['FASTRTPS_DEFAULT_PROFILES_FILE'] = fastdds_config

    xacro_file = os.path.join(pkg_path, 'urdf', 'wheel_loader.urdf.xacro')
    controller_config = os.path.join(pkg_path, 'config', 'wheel_loader_controllers.yaml')
    doc = xacro.process_file(xacro_file, mappings={'controller_config': controller_config})
    robot_desc = doc.toxml()

    world_file = os.path.join(pkg_path, 'worlds', 'construction_site.sdf')
    if not os.path.exists(world_file):
        world_file = 'empty.sdf'

    gazebo_env = os.environ.copy()
    gazebo_env['IGN_GAZEBO_SYSTEM_PLUGIN_PATH'] = plugin_path
    gazebo_env['IGN_GAZEBO_RESOURCE_PATH'] = resource_path
    if disable_shm and os.path.exists(fastdds_config):
        gazebo_env['FASTRTPS_DEFAULT_PROFILES_FILE'] = fastdds_config

    if use_gui:
        print("[wheel_loader_gazebo] GUI mode enabled")
        gazebo = ExecuteProcess(
            cmd=['ign', 'gazebo', '-r', '-v', '4', world_file],
            output='screen',
            shell=False,
            additional_env=gazebo_env
        )
    else:
        print("[wheel_loader_gazebo] Headless mode enabled")
        gazebo = ExecuteProcess(
            cmd=['ign', 'gazebo', '-s', '-r', '-v', '4', world_file],
            output='screen',
            shell=False,
            additional_env=gazebo_env
        )

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[{'robot_description': robot_desc, 'use_sim_time': True}]
    )

    spawn_robot = Node(
        package='ros_gz_sim',
        executable='create',
        name='create_wheel_loader',
        arguments=['-name', 'wheel_loader', '-topic', 'robot_description', '-x', '0.0', '-y', '0.0', '-z', '0.8'],
        output='screen',
        parameters=[{'use_sim_time': True}]
    )

    ros_gz_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='ros_gz_bridge',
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

    wheel_loader_state_publisher = Node(
        package='wheel_loader_description',
        executable='wheel_loader_state_publisher',
        name='wheel_loader_state_publisher',
        output='screen',
        parameters=[{'use_sim_time': True}]
    )

    material_pile_manager = Node(
        package='wheel_loader_description',
        executable='material_pile_manager.py',
        name='material_pile_manager',
        output='screen',
        parameters=[{'use_sim_time': True}]
    )

    odom_tf_publisher = Node(
        package='wheel_loader_description',
        executable='odom_tf_publisher.py',
        name='odom_tf_publisher',
        output='screen',
        parameters=[{'use_sim_time': True}]
    )

    scene_visualizer = Node(
        package='wheel_loader_description',
        executable='scene_visualizer.py',
        name='scene_visualizer',
        output='screen',
        parameters=[{'use_sim_time': True}]
    )

    spawner_joint_state = Node(
        package='controller_manager',
        executable='spawner',
        name='spawner_joint_state_broadcaster',
        output='screen',
        arguments=['joint_state_broadcaster', '--controller-manager', 'controller_manager'],
        parameters=[{'use_sim_time': True}],
        respawn=False
    )

    spawner_all = Node(
        package='controller_manager',
        executable='spawner',
        name='spawner_all_controllers',
        output='screen',
        arguments=[
            'wheel_velocity_controller',
            'articulation_velocity_controller',
            'boom_position_controller',
            'bucket_position_controller',
            '--controller-manager', 'controller_manager',
            '--activate-as-group',
        ],
        parameters=[{'use_sim_time': True}],
        respawn=False
    )

    actions = [
        gazebo,
        robot_state_publisher,
        spawn_robot,
        ros_gz_bridge,
        wheel_loader_state_publisher,
        material_pile_manager,
        odom_tf_publisher,
        scene_visualizer,
        spawner_joint_state,
        spawner_all,
    ]

    if use_gui:
        rviz_config = os.path.join(pkg_path, 'rviz', 'wheel_loader.rviz')
        rviz = Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            arguments=['-d', rviz_config] if os.path.exists(rviz_config) else [],
            output='screen',
            parameters=[{'use_sim_time': True}]
        )
        lidar_frame_alias = Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='lidar_frame_alias',
            arguments=[
                '--x', '0', '--y', '0', '--z', '0',
                '--roll', '0', '--pitch', '0', '--yaw', '0',
                '--frame-id', 'lidar_link',
                '--child-frame-id', 'wheel_loader/front_chassis_link/lidar',
            ],
            output='screen',
        )
        set_camera_pose = ExecuteProcess(
            cmd=[
                'ign', 'service',
                '-s', '/gui/move_to/pose',
                '--reqtype', 'ignition.msgs.GUICamera',
                '--reptype', 'ignition.msgs.Boolean',
                '--timeout', '5000',
                '--req', (
                    'pose: { position: { x: -10, y: -10, z: 6.5 }, '
                    'orientation: { x: -0.0817177315, y: 0.2076021705, '
                    'z: 0.3570403029, w: 0.9070533464 } }'
                ),
            ],
            output='screen',
        )
        actions.extend([
            rviz,
            lidar_frame_alias,
            TimerAction(period=5.0, actions=[set_camera_pose]),
        ])

    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'gui',
            default_value='false',
            description='Enable GUI: true/false'
        ),
        DeclareLaunchArgument(
            'disable_shm',
            default_value='false',
            description='Use the bundled Fast DDS profile with shared memory disabled'
        ),
        OpaqueFunction(function=launch_setup),
    ])
