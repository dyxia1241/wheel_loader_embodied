#!/bin/bash
# 启动 Gazebo 仿真的脚本

# 设置环境变量
export IGN_GAZEBO_SYSTEM_PLUGIN_PATH=/opt/ros/humble/lib:$IGN_GAZEBO_SYSTEM_PLUGIN_PATH
export IGN_GAZEBO_RESOURCE_PATH=@RESOURCE_PATH@:$IGN_GAZEBO_RESOURCE_PATH

# 启动 Gazebo
ign gazebo -r -v 2 @WORLD_FILE@