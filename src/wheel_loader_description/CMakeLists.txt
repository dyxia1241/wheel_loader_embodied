cmake_minimum_required(VERSION 3.8)
project(wheel_loader_description)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclpy REQUIRED)
find_package(std_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)

ament_python_install_package(${PROJECT_NAME})

# C++ teleop node
add_executable(wheel_loader_teleop src/wheel_loader_teleop.cpp)
ament_target_dependencies(wheel_loader_teleop
  rclcpp
  std_msgs
  geometry_msgs
)

# 铰接点定位状态发布节点
add_executable(wheel_loader_state_publisher src/wheel_loader_state_publisher.cpp)
ament_target_dependencies(wheel_loader_state_publisher
  rclcpp
  std_msgs
  geometry_msgs
  sensor_msgs
  nav_msgs
)

install(TARGETS
  wheel_loader_teleop
  wheel_loader_state_publisher
  DESTINATION lib/${PROJECT_NAME}
)

install(PROGRAMS
  scripts/material_pile_manager.py
  scripts/scene_visualizer.py
  scripts/odom_tf_publisher.py
  scripts/articulated_controller.py
  scripts/articulated_teleop.py
  scripts/vision_scoop_policy_node.py
  scripts/verify_gazebo_vision_closed_loop.py
  DESTINATION lib/${PROJECT_NAME}
)

install(
  DIRECTORY launch config urdf rviz worlds
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
