#!/usr/bin/env python3
"""
发布 odom → base_link 的 TF 变换
"""
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TransformStamped
import tf2_ros


class OdomTfPublisher(Node):
    def __init__(self):
        super().__init__('odom_tf_publisher', automatically_declare_parameters_from_overrides=True)

        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)

        self.odom_sub = self.create_subscription(
            Odometry,
            '/model/wheel_loader/odometry',
            self.odom_callback,
            10
        )

        self.last_stamp_ns = 0
        self.get_logger().info('odom TF 发布节点已启动')

    def odom_callback(self, msg):
        t = TransformStamped()
        t.header.frame_id = 'odom'
        t.child_frame_id = 'base_link'

        # 确保时间戳单调递增（防止TF buffer检测到时间跳回）
        msg_stamp_ns = Time.from_msg(msg.header.stamp).nanoseconds
        if msg_stamp_ns <= self.last_stamp_ns:
            self.last_stamp_ns += 1
            t.header.stamp = Time(nanoseconds=self.last_stamp_ns).to_msg()
        else:
            self.last_stamp_ns = msg_stamp_ns
            t.header.stamp = msg.header.stamp

        t.transform.translation.x = msg.pose.pose.position.x
        t.transform.translation.y = msg.pose.pose.position.y
        t.transform.translation.z = msg.pose.pose.position.z

        t.transform.rotation.x = msg.pose.pose.orientation.x
        t.transform.rotation.y = msg.pose.pose.orientation.y
        t.transform.rotation.z = msg.pose.pose.orientation.z
        t.transform.rotation.w = msg.pose.pose.orientation.w

        self.tf_broadcaster.sendTransform(t)


def main(args=None):
    rclpy.init(args=args)
    node = OdomTfPublisher()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
