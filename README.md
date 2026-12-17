# 轮式装载机具身铲装仿真系统

> **最新研究主线与换机复现入口（Isaac Lab 分层纯视觉铲装）**：
> - 主线计划与最新实测进展：[`docs/主线计划与进展.md`](docs/主线计划与进展.md)（纯机载视觉在 5 组未见场景达成 **5/5 零违规一次过、平均送达 56.2 块**，连续 6 铲清运 **118–121/160 块**）
> - **新机器一键配环境与全链路复现指南**：[`docs/REPRODUCE.md`](docs/REPRODUCE.md)
> - 最新双周会汇报稿（2026-12-17）：[`docs/2026-12-17_双周会_电铲具身进展.md`](docs/2026-12-17_双周会_电铲具身进展.md)
> - 连续 6 铲纯视觉展示视频：[`docs/pics/2026-12-17/2026-12-17_two_scoop_v6_vision_6scoop_showcase.mp4`](docs/pics/2026-12-17/2026-12-17_two_scoop_v6_vision_6scoop_showcase.mp4)

---

## ROS 2 + Gazebo 基础仿真操作说明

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

### 第三步：运动学控制器

```bash
cd ~/gazebo_utils
source /opt/ros/humble/setup.bash
source install/setup.bash

# 启动运动学控制器
ros2 run wheel_loader_description articulated_controller.py
```

### 第四步：键盘遥控

```bash
cd ~/gazebo_utils
source /opt/ros/humble/setup.bash
source install/setup.bash

ros2 run wheel_loader_description articulated_teleop.py
```

#### 按键说明

| 按键 | 功能 | 说明 |
|------|------|------|
| W | 前进 | 增加前轮速度，最大 5.0 m/s |
| S | 后退 | 减小前轮速度，最小 -5.0 m/s |
| A | 左转 | 增加铰接角变化率，最大 0.5 rad/s |
| D | 右转 | 减小铰接角变化率，最小 -0.5 rad/s |
| Q | 大臂举升 | 增加大臂角度，正方向向上运动 |
| E | 大臂下降 | 减小大臂角度 |
| Z | 铲斗翻转 | 增加铲斗角度 |
| C | 铲斗回正 | 减小铲斗角度 |
| X | 停止所有运动 | 急停 |
| Ctrl+C | 退出遥控 | |

---

## 控制接口

### 输入话题

| 话题名 | 类型 | 说明 |
|--------|------|------|
| /front_axle_velocity | std_msgs/Float64 | 前轮线速度 v_f (m/s) |
| /articulation_rate | std_msgs/Float64 | 铰接角变化率 γ̇ (rad/s) |

### 输出话题

| 话题名 | 类型 | 说明 |
|--------|------|------|
| /wheel_velocity_controller/commands | std_msgs/Float64MultiArray | 四轮角速度 [fl, fr, rl, rr] (rad/s) |
| /articulation_velocity_controller/commands | std_msgs/Float64MultiArray | 铰接角速度指令 (rad/s) |
| /boom_position_controller/commands | std_msgs/Float64MultiArray | 大臂角度指令 (rad) |
| /bucket_position_controller/commands | std_msgs/Float64MultiArray | 铲斗角度指令 (rad) |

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

---

## 运动学模型

### 车辆参数

| 参数 | 值 | 说明 |
|------|-----|------|
| L_f | 2.25 m | 铰接点到前轴距离 |
| L_r | 2.25 m | 铰接点到后轴距离 |
| wheel_radius | 0.8 m | 轮子半径 |
| track_width | 2.2 m | 轮距 |

### 运动学公式

```
ω = (v_f · sin(γ) + L_r · γ̇) / (L_r + L_f · cos(γ))

v_r = v_f · cos(γ) + L_f · ω · sin(γ)

R_f = L_f / tan(γ)
R_r = (L_r + L_f · cos(γ)) / sin(γ)

v_fl = ω × (R_f + W/2)    // 左前轮（外侧）
v_fr = ω × (R_f - W/2)    // 右前轮（内侧）
v_rl = ω × (R_r + W/2)    // 左后轮（外侧）
v_rr = ω × (R_r - W/2)    // 右后轮（内侧）
```

### 控制逻辑

1. 车辆静止时（v_f = 0）：所有轮子速度强制为0，按A/D只改变铰接角
2. 前轮速度恒定：前轮平均速度始终等于设定值 v_f
3. 差速转向：根据铰接角计算各轮子速度，实现内侧/外侧车轮速度差异

---

## 控制器列表

| 控制器名称 | 类型 | 状态 | 控制对象 |
|------------|------|------|----------|
| joint_state_broadcaster | JointStateBroadcaster | active | 所有关节状态发布 |
| wheel_velocity_controller | JointGroupVelocityController | active | 四轮速度控制 |
| articulation_velocity_controller | JointGroupVelocityController | active | 铰接转向角速度 |
| boom_position_controller | JointGroupPositionController | active | 大臂举升角度 |
| bucket_position_controller | JointGroupPositionController | active | 铲斗翻转角度 |

---

## 直接命令控制

### 前进（速度 2.5 rad/s = 2.0 m/s）

```bash
ros2 topic pub -r 10 /front_axle_velocity std_msgs/msg/Float64 "{data: 2.0}"
```

### 左转（铰接角变化率 0.3 rad/s）

```bash
ros2 topic pub -r 10 /articulation_rate std_msgs/msg/Float64 "{data: 0.3}"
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
ros2 topic pub -1 /articulation_velocity_controller/commands std_msgs/msg/Float64MultiArray "{data: [0.0]}"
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
│   ├── articulated_controller.py              # 运动学控制器
│   ├── articulated_teleop.py                 # 键盘遥控节点
│   ├── material_pile_manager.py               # 料堆消耗管理节点
│   └── odom_tf_publisher.py                   # 里程计TF发布
├── rviz/
│   └── wheel_loader.rviz                      # RViz 配置
└── src/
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

确保 Fixed Frame 设置为 `odom`，并检查 `robot_description` 话题是否有数据。

### 2. 控制器加载失败

检查 `gz_ros2_control` 是否正确加载，确认 `IGN_GAZEBO_SYSTEM_PLUGIN_PATH` 环境变量包含 ROS2 库路径。

### 3. FastDDS XMLPARSER 警告

将以下内容添加到 `~/.bashrc`：

```bash
export FASTRTPS_DEFAULT_PROFILES_FILE=$HOME/gazebo_utils/install/share/wheel_loader_description/config/fastdds_no_shm.xml
```

### 4. OpenGL 错误

确保显卡驱动正确安装，运行 `glxinfo | grep "OpenGL renderer"` 验证。

### 5. 残留进程清理

```bash
# 关闭后重新启动，确保没有残留进程
pkill -9 -f "ign|gazebo|rviz|ros2"

# 或更精确地清理
kill -9 $(ps aux | grep -E "odom_tf|material_pile|robot_state|ros_gz|ign|spawner|wheel_loader_state" | grep -v grep | awk '{print $2}') 2>/dev/null
```

---

## 版本信息

- ROS2：Humble Hawksbill
- Gazebo：Fortress
- ros2_control：2.5.x
- gz_ros2_control：2.5.x
