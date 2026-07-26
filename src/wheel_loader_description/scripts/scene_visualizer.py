#!/usr/bin/env python3
"""
发布场景物体（围栏、料堆）的MarkerArray消息供RViz可视化
坐标与construction_site.sdf完全对齐
"""
import rclpy
from rclpy.node import Node
from visualization_msgs.msg import Marker, MarkerArray
import math


class SceneVisualizer(Node):
    def __init__(self):
        super().__init__('scene_visualizer', automatically_declare_parameters_from_overrides=True)

        self.marker_pub = self.create_publisher(MarkerArray, '/scene_markers', 10)

        # 场景参数（与SDF文件一致）
        self.wall_height = 2.0  # 围墙高度
        self.scene_width = 50.0  # x方向宽度
        self.scene_length = 150.0  # y方向长度

        # 料堆参数（与SDF文件一致）
        self.pile_positions = [
            [-15.0, -65.0, 0.5],  # 料堆1，z=0.5（半高在地面上）
        ]
        self.pile_radii = [6.0]

        # 发布场景标记
        self.timer = self.create_timer(1.0, self.publish_scene_markers)
        self.get_logger().info('场景可视化节点已启动')

    def publish_scene_markers(self):
        markers = MarkerArray()

        # 围墙标记
        wall_marker_id = 0

        # 后墙（y = -75），对应SDF中的back_wall
        wall_marker = self.create_wall_marker(
            wall_marker_id,
            0.0, -75.0, self.wall_height / 2,
            52.0, 0.4, 2.0,
            [0.6, 0.55, 0.45, 1.0]
        )
        markers.markers.append(wall_marker)
        wall_marker_id += 1

        # 前墙（y = 75），对应SDF中的front_wall
        wall_marker = self.create_wall_marker(
            wall_marker_id,
            0.0, 75.0, self.wall_height / 2,
            52.0, 0.4, 2.0,
            [0.6, 0.55, 0.45, 1.0]
        )
        markers.markers.append(wall_marker)
        wall_marker_id += 1

        # 左墙（x = -25），对应SDF中的left_wall
        wall_marker = self.create_wall_marker(
            wall_marker_id,
            -25.0, 0.0, self.wall_height / 2,
            0.4, 152.0, 2.0,
            [0.6, 0.55, 0.45, 1.0]
        )
        markers.markers.append(wall_marker)
        wall_marker_id += 1

        # 右墙（x = 25），对应SDF中的right_wall
        wall_marker = self.create_wall_marker(
            wall_marker_id,
            25.0, 0.0, self.wall_height / 2,
            0.4, 152.0, 2.0,
            [0.6, 0.55, 0.45, 1.0]
        )
        markers.markers.append(wall_marker)
        wall_marker_id += 1

        # 料堆标记（与SDF文件一致）
        pile_marker_id = 100
        for i, (pos, radius) in enumerate(zip(self.pile_positions, self.pile_radii)):
            pile_marker = self.create_pile_marker(
                pile_marker_id,
                pos[0], pos[1], pos[2],
                radius,
                [0.7, 0.5, 0.3, 1.0]
            )
            markers.markers.append(pile_marker)
            pile_marker_id += 1

        # 地面标记
        ground_marker = Marker()
        ground_marker.header.frame_id = 'odom'
        ground_marker.header.stamp = self.get_clock().now().to_msg()
        ground_marker.id = 200
        ground_marker.type = Marker.CUBE
        ground_marker.action = Marker.ADD
        ground_marker.pose.position.x = 0.0
        ground_marker.pose.position.y = 0.0
        ground_marker.pose.position.z = -0.05
        ground_marker.pose.orientation.w = 1.0
        ground_marker.scale.x = 52.0
        ground_marker.scale.y = 152.0
        ground_marker.scale.z = 0.1
        ground_marker.color.r = 0.3
        ground_marker.color.g = 0.5
        ground_marker.color.b = 0.3
        ground_marker.color.a = 0.8
        ground_marker.lifetime.sec = 0
        markers.markers.append(ground_marker)

        self.marker_pub.publish(markers)

    def create_wall_marker(self, id, x, y, z, length, width, height, color):
        marker = Marker()
        marker.header.frame_id = 'odom'
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.id = id
        marker.type = Marker.CUBE
        marker.action = Marker.ADD
        marker.pose.position.x = float(x)
        marker.pose.position.y = float(y)
        marker.pose.position.z = float(z)
        marker.pose.orientation.w = 1.0
        marker.scale.x = float(length)
        marker.scale.y = float(width)
        marker.scale.z = float(height)
        marker.color.r = float(color[0])
        marker.color.g = float(color[1])
        marker.color.b = float(color[2])
        marker.color.a = float(color[3])
        marker.lifetime.sec = 0
        return marker

    def create_pile_marker(self, id, x, y, z, radius, color):
        marker = Marker()
        marker.header.frame_id = 'odom'
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.id = id
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x = float(x)
        marker.pose.position.y = float(y)
        marker.pose.position.z = float(z)
        marker.pose.orientation.w = 1.0
        marker.scale.x = float(radius * 2)
        marker.scale.y = float(radius * 2)
        marker.scale.z = float(radius * 2)
        marker.color.r = float(color[0])
        marker.color.g = float(color[1])
        marker.color.b = float(color[2])
        marker.color.a = float(color[3])
        marker.lifetime.sec = 0
        return marker


def main(args=None):
    rclpy.init(args=args)
    node = SceneVisualizer()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()