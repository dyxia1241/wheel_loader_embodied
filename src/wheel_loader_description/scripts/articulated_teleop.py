#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, Float64MultiArray
import sys
import select
import tty
import termios


class ArticulatedTeleop(Node):
    def __init__(self):
        super().__init__('articulated_teleop')

        self.max_vf = 5.0
        self.max_gamma_dot = 0.5
        self.vf_step = 0.5
        self.gamma_dot_step = 0.05

        self.v_f = 0.0
        self.gamma_dot = 0.0
        self.boom_angle = 0.0
        self.bucket_angle = 0.0

        self.vf_pub = self.create_publisher(Float64, '/front_axle_velocity', 10)
        self.gamma_dot_pub = self.create_publisher(Float64, '/articulation_rate', 10)
        self.boom_pub = self.create_publisher(Float64MultiArray, '/boom_position_controller/commands', 10)
        self.bucket_pub = self.create_publisher(Float64MultiArray, '/bucket_position_controller/commands', 10)

        self.settings = termios.tcgetattr(sys.stdin)

        self.timer = self.create_timer(0.02, self.timer_callback)

        self.get_logger().info("=" * 50)
        self.get_logger().info("  铰接车辆运动学遥控节点")
        self.get_logger().info("=" * 50)
        self.get_logger().info("  W/S - 前进/后退 (前轮线速度)")
        self.get_logger().info("  A/D - 左转/右转 (铰接角变化率)")
        self.get_logger().info("  Q/E - 大臂举升/下降")
        self.get_logger().info("  Z/C - 铲斗翻转/回正")
        self.get_logger().info("  X   - 停止所有运动")
        self.get_logger().info("=" * 50)

    def get_key(self):
        tty.setraw(sys.stdin.fileno())
        select.select([sys.stdin], [], [], 0)
        key = sys.stdin.read(1)
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.settings)
        return key

    def process_input(self):
        try:
            key = self.get_key()
            if key == 'w' or key == 'W':
                self.v_f = min(self.v_f + self.vf_step, self.max_vf)
                self.get_logger().info(f"前进速度: {self.v_f:.2f} m/s")
            elif key == 's' or key == 'S':
                self.v_f = max(self.v_f - self.vf_step, -self.max_vf)
                self.get_logger().info(f"后退速度: {self.v_f:.2f} m/s")
            elif key == 'a' or key == 'A':
                self.gamma_dot = min(self.gamma_dot + self.gamma_dot_step, self.max_gamma_dot)
                self.get_logger().info(f"左转率: {self.gamma_dot:.2f} rad/s")
            elif key == 'd' or key == 'D':
                self.gamma_dot = max(self.gamma_dot - self.gamma_dot_step, -self.max_gamma_dot)
                self.get_logger().info(f"右转率: {self.gamma_dot:.2f} rad/s")
            elif key == 'x' or key == 'X':
                self.v_f = 0.0
                self.gamma_dot = 0.0
                self.get_logger().info("停止所有运动")
            elif key == 'q' or key == 'Q':
                self.boom_angle = min(self.boom_angle + 0.03, 0.96)
                self.get_logger().info(f"大臂角度: {self.boom_angle:.2f} rad")
            elif key == 'e' or key == 'E':
                self.boom_angle = max(self.boom_angle - 0.03, -0.17)
                self.get_logger().info(f"大臂角度: {self.boom_angle:.2f} rad")
            elif key == 'z' or key == 'Z':
                self.bucket_angle = min(self.bucket_angle + 0.03, 0.79)
                self.get_logger().info(f"铲斗角度: {self.bucket_angle:.2f} rad")
            elif key == 'c' or key == 'C':
                self.bucket_angle = max(self.bucket_angle - 0.03, -1.05)
                self.get_logger().info(f"铲斗角度: {self.bucket_angle:.2f} rad")
        except:
            pass

    def timer_callback(self):
        self.process_input()

        vf_msg = Float64()
        vf_msg.data = self.v_f
        self.vf_pub.publish(vf_msg)

        gamma_dot_msg = Float64()
        gamma_dot_msg.data = self.gamma_dot
        self.gamma_dot_pub.publish(gamma_dot_msg)

        boom_msg = Float64MultiArray()
        boom_msg.data = [self.boom_angle]
        self.boom_pub.publish(boom_msg)

        bucket_msg = Float64MultiArray()
        bucket_msg.data = [self.bucket_angle]
        self.bucket_pub.publish(bucket_msg)

    def __del__(self):
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.settings)


def main(args=None):
    rclpy.init(args=args)
    teleop = ArticulatedTeleop()
    rclpy.spin(teleop)
    teleop.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()