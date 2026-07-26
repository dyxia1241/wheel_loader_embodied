#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, Float64MultiArray
from sensor_msgs.msg import JointState
import math


class ArticulatedController(Node):
    def __init__(self):
        super().__init__('articulated_controller')

        self.L_f = self.declare_parameter('L_f', 2.25).value
        self.L_r = self.declare_parameter('L_r', 2.25).value
        self.wheel_radius = self.declare_parameter('wheel_radius', 0.8).value
        self.track_width = self.declare_parameter('track_width', 2.2).value
        self.max_gamma = self.declare_parameter('max_articulation_angle', 0.610865).value

        self.gamma = 0.0
        self.v_f = 0.0
        self.gamma_dot = 0.0
        self.target_gamma = 0.0

        self.create_subscription(Float64, '/front_axle_velocity', self.vf_callback, 10)
        self.create_subscription(Float64, '/articulation_rate', self.gamma_dot_callback, 10)
        self.create_subscription(JointState, '/joint_states', self.joint_state_callback, 10)

        self.wheel_pub = self.create_publisher(Float64MultiArray, '/wheel_velocity_controller/commands', 10)
        self.articulation_pub = self.create_publisher(Float64MultiArray, '/articulation_velocity_controller/commands', 10)

        self.timer = self.create_timer(0.02, self.timer_callback)

        self.get_logger().info("铰接车辆运动学控制器已启动")
        self.get_logger().info(f"L_f={self.L_f}m, L_r={self.L_r}m, wheel_radius={self.wheel_radius}m, track_width={self.track_width}m")

    def vf_callback(self, msg):
        self.v_f = msg.data

    def gamma_dot_callback(self, msg):
        self.gamma_dot = msg.data

    def joint_state_callback(self, msg):
        for i, name in enumerate(msg.name):
            if name == 'articulation_joint':
                self.gamma = msg.position[i]
                break

    def timer_callback(self):
        sin_g = math.sin(self.gamma)
        cos_g = math.cos(self.gamma)
        tan_g = math.tan(self.gamma)

        denom = self.L_r + self.L_f * cos_g
        if abs(denom) < 1e-6:
            denom = 1e-6

        if abs(self.v_f) < 1e-3:
            v_fl = v_fr = v_rl = v_rr = 0.0
        elif abs(self.gamma) < 1e-3:
            v_fl = v_fr = v_rl = v_rr = self.v_f
        else:
            R_f = self.L_f / tan_g
            R_r = denom / sin_g
            W_half = self.track_width / 2

            v_fl = self.v_f * (R_f + W_half) / R_f
            v_fr = self.v_f * (R_f - W_half) / R_f

            omega = self.v_f * sin_g / denom
            v_rl = omega * (R_r + W_half)
            v_rr = omega * (R_r - W_half)

        wheel_commands = Float64MultiArray()
        wheel_commands.data = [
            v_fl / self.wheel_radius,
            v_fr / self.wheel_radius,
            v_rl / self.wheel_radius,
            v_rr / self.wheel_radius
        ]
        self.wheel_pub.publish(wheel_commands)

        clamped_gamma_dot = self.gamma_dot
        if self.gamma >= self.max_gamma and self.gamma_dot > 0:
            clamped_gamma_dot = 0.0
        elif self.gamma <= -self.max_gamma and self.gamma_dot < 0:
            clamped_gamma_dot = 0.0

        articulation_msg = Float64MultiArray()
        articulation_msg.data = [clamped_gamma_dot]
        self.articulation_pub.publish(articulation_msg)


def main(args=None):
    rclpy.init(args=args)
    controller = ArticulatedController()
    rclpy.spin(controller)
    controller.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()