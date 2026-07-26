# 轮式装载机仿真系统 - 操作说明

## 项目简介

本项目基于 ROS2 Humble + Gazebo Fortress 构建轮式装载机仿真环境，实现铰接式车辆运动控制、传感器数据采集和状态监控。

**核心特性：**
- 铰接式车辆结构（base_link 位于中央铰接点）
- 四轮驱动 + 铰接转向
- 大臂举升 + 铲斗翻转控制
- 激光雷达、相机、IMU、GPS 传感器
- 键盘遥控 + 话题控制
- 料场仿真场景（50m×150m）+ 可消耗料堆

---

## 环境要求

- Ubuntu 22.04 LTS
- ROS2 Humble
- Gazebo Fortress
- NVIDIA GPU（推荐）

---

## 快速开始

### 第一步：编译项目

```bash
cd ~/gazebo_utils
source /opt/ros/humble/setup.bash
colcon build --packages-select wheel_loader_description
```

### 第二步：启动仿真

```bash
cd ~/gazebo_utils
source /opt/ros/humble/setup.bash
source install/setup.bash

# 带 GUI（Gazebo + RViz）
ros2 launch wheel_loader_description wheel_loader_gazebo.launch.py gui:=true

# 或不带 GUI（纯后端仿真）
ros2 launch wheel_loader_description wheel_loader_gazebo.launch.py gui:=false

# 自动检测模式（默认）
ros2 launch wheel_loader_description wheel_loader_gazebo.launch.py
```

### 第三步：键盘遥控

打开新终端：

```bash
cd ~/gazebo_utils
source /opt/ros/humble/setup.bash
source install/setup.bash

ros2 run wheel_loader_description wheel_loader_teleop
```

#### 按键说明

| 按键 | 功能 |
|------|------|
| W | 前进 |
| S | 后退 |
| A | 左转（铰接转向） |
| D | 右转（铰接转向） |
| Q | 大臂举升 |
| E | 大臂下降 |
| Z | 铲斗翻转 |
| C | 铲斗回正 |
| X | 停止所有运动 |
| Ctrl+C | 退出遥控 |

---

## 控制器列表

| 控制器名称 | 类型 | 状态 | 控制对象 |
|------------|------|------|----------|
| joint_state_broadcaster | JointStateBroadcaster | active | 所有关节状态发布 |
| wheel_velocity_controller | JointGroupVelocityController | active | 四轮速度控制 |
| articulation_position_controller | JointGroupPositionController | active | 铰接转向角度 |
| boom_position_controller | JointGroupPositionController | active | 大臂举升角度 |
| bucket_position_controller | JointGroupPositionController | active | 铲斗翻转角度 |

---

## 话题列表

### 控制话题

| 话题名 | 类型 | 说明 |
|--------|------|------|
| /wheel_velocity_controller/commands | std_msgs/Float64MultiArray | 四轮速度 [fl, fr, rl, rr] (rad/s) |
| /articulation_position_controller/commands | std_msgs/Float64MultiArray | 铰接角度 [-1.0, 1.0] (rad) |
| /boom_position_controller/commands | std_msgs/Float64MultiArray | 大臂角度 [0.0, 1.5] (rad) |
| /bucket_position_controller/commands | std_msgs/Float64MultiArray | 铲斗角度 [-0.5, 0.5] (rad) |

### 状态话题

| 话题名 | 类型 | 说明 |
|--------|------|------|
| /joint_states | sensor_msgs/JointState | 所有关节状态 |
| /wheel_loader/odom | nav_msgs/Odometry | 铰接点里程计 |
| /wheel_loader/articulation_state | std_msgs/Float64MultiArray | 铰接状态 [x,y,z,theta,vx,vy,vz,wz] |
| /wheel_loader/bucket_state | std_msgs/Float64MultiArray | 铲斗状态 [height, articulation, 四轮坐标] |
| /model/wheel_loader/odometry | nav_msgs/Odometry | Gazebo 原始里程计 |

### 传感器话题

| 话题名 | 类型 | 说明 |
|--------|------|------|
| /lidar | sensor_msgs/LaserScan | 激光雷达扫描数据 |
| /lidar/points | sensor_msgs/PointCloud2 | 激光点云 |
| /camera | sensor_msgs/Image | 相机图像 |
| /camera_info | sensor_msgs/CameraInfo | 相机内参 |
| /imu | sensor_msgs/Imu | IMU 数据 |
| /gps | sensor_msgs/NavSatFix | GPS 数据 |

### 料堆状态话题

| 话题名 | 类型 | 说明 |
|--------|------|------|
| /material_pile_levels | std_msgs/Float64MultiArray | 5 个料堆的当前半径 |
| /total_material | std_msgs/Float64 | 剩余物料百分比 |

---

## 直接命令控制

### 前进（速度 3 rad/s）

```bash
ros2 topic pub -r 10 /wheel_velocity_controller/commands std_msgs/msg/Float64MultiArray "{data: [3.0, 3.0, 3.0, 3.0]}"
```

### 左转（铰接角度 0.3 rad）

```bash
ros2 topic pub -1 /articulation_position_controller/commands std_msgs/msg/Float64MultiArray "{data: [0.3]}"
```

### 大臂举升（0.5 rad）

```bash
ros2 topic pub -1 /boom_position_controller/commands std_msgs/msg/Float64MultiArray "{data: [0.5]}"
```

### 铲斗翻转（0.3 rad）

```bash
ros2 topic pub -1 /bucket_position_controller/commands std_msgs/msg/Float64MultiArray "{data: [0.3]}"
```

### 停止

```bash
ros2 topic pub -1 /wheel_velocity_controller/commands std_msgs/msg/Float64MultiArray "{data: [0.0, 0.0, 0.0, 0.0]}"
ros2 topic pub -1 /articulation_position_controller/commands std_msgs/msg/Float64MultiArray "{data: [0.0]}"
ros2 topic pub -1 /boom_position_controller/commands std_msgs/msg/Float64MultiArray "{data: [0.0]}"
ros2 topic pub -1 /bucket_position_controller/commands std_msgs/msg/Float64MultiArray "{data: [0.0]}"
```

---

## 仿真场景

### 料场场景（construction_site.sdf）

**尺寸：** 50m × 150m

**布局：**
- 四周围墙（高度 0.5m，混凝土材质）
- 料堆位于西南角（坐标: x=-15m, y=-65m）
- 料堆由 5 个球体叠加组成，半径范围 4.5m ~ 8m
- 装载机初始位置在场地中央

### 料堆消耗系统

料堆会随铲斗铲料而逐渐减少：

**工作原理：**
1. 料堆管理节点监听铲斗关节状态，计算铲斗位置
2. 当铲斗进入料堆范围且有运动速度时，触发消耗
3. 消耗速度与铲斗移动速度成正比
4. 每个料堆有最小半径限制（0.5m），防止完全消失

**查看料堆状态：**

```bash
ros2 topic echo /total_material --once
ros2 topic echo /material_pile_levels --once
```

---

## 常用调试命令

### 查看控制器状态

```bash
ros2 control list_controllers
```

### 查看关节状态

```bash
ros2 topic echo /joint_states --once
```

### 查看 TF 树

```bash
ros2 run tf2_tools view_frames
```

### 查看所有话题

```bash
ros2 topic list
```

### 查看话题信息

```bash
ros2 topic info /joint_states
```

---

## 项目结构

```
wheel_loader_description/
├── launch/
│   ├── wheel_loader_gazebo.launch.py          # 主启动文件（自动检测GUI）
│   └── wheel_loader_gazebo_headless.launch.py # 无界面版启动文件
├── urdf/
│   ├── wheel_loader.urdf.xacro                # 主模型文件
│   ├── chassis.xacro                          # 底盘/铰接结构
│   ├── wheels.xacro                           # 轮子
│   ├── boom.xacro                             # 大臂/铲斗
│   ├── sensors.xacro                          # 传感器
│   ├── ros2_control.xacro                     # ros2_control 配置
│   └── materials.xacro                        # 材质定义
├── config/
│   ├── wheel_loader_controllers.yaml          # 控制器配置
│   └── fastdds_no_shm.xml                     # FastDDS 配置
├── worlds/
│   └── construction_site.sdf                  # 料场仿真场景
├── scripts/
│   └── material_pile_manager.py               # 料堆消耗管理节点
├── rviz/
│   └── wheel_loader.rviz                      # RViz 配置
└── src/
    ├── wheel_loader_teleop.cpp                # 键盘遥控节点
    └── wheel_loader_state_publisher.cpp       # 铰接点状态发布节点
```

---

## 坐标系说明

- **base_link**：中央铰接点，位于前后车架之间的铰接销轴中心
- **rear_chassis_link**：后车架，通过 fixed 关节连接到 base_link
- **front_chassis_link**：前车架，通过 revolute 关节（articulation_joint）连接到 base_link
- **+X**：向前（指向前车架）
- **+Z**：向上

---

## 常见问题

### 1. RViz 显示白色模型

确保 Fixed Frame 设置为 `base_link`，并检查 `robot_description` 话题是否有数据。

### 2. 控制器加载失败

检查 `gz_ros2_control` 是否正确加载，确认 `IGN_GAZEBO_SYSTEM_PLUGIN_PATH` 环境变量包含 ROS2 库路径。

### 3. FastDDS XMLPARSER 警告

将以下内容添加到 `~/.bashrc`：

```bash
export FASTRTPS_DEFAULT_PROFILES_FILE=$HOME/gazebo_utils/install/share/wheel_loader_description/config/fastdds_no_shm.xml
```

### 4. OpenGL 错误

确保显卡驱动正确安装，运行 `glxinfo | grep "OpenGL renderer"` 验证。

---

## 版本信息

- ROS2：Humble Hawksbill
- Gazebo：Fortress
- ros2_control：2.5.x
- gz_ros2_control：2.5.x

# 关闭后重新启动，确保没有残留进程
pkill -9 -f "ign|gazebo|rviz|ros2"

kill -9 $(ps aux | grep -E "odom_tf|material_pile|robot_state|ros_gz|ign|spawner|wheel_loader_state" | grep -v grep | awk '{print $2}') 2>/dev/null
