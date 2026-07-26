#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from tf2_ros import TransformListener, Buffer
from geometry_msgs.msg import TransformStamped
from std_msgs.msg import Float64, Float64MultiArray
from sensor_msgs.msg import JointState
import math

class MaterialPileManager(Node):
    def __init__(self):
        # 确保 use_sim_time 参数被正确声明和使用
        super().__init__('material_pile_manager', automatically_declare_parameters_from_overrides=True)

        self.declare_parameter('bucket_collision_radius', 1.5)
        self.declare_parameter('consumption_rate', 0.05)
        self.declare_parameter('min_radius', 0.5)
        self.declare_parameter('pile_radii', [8.0, 6.0, 5.5, 5.0, 4.5])
        
        default_positions = [-15.0, -65.0, 2.0, -10.0, -62.0, 1.5, -20.0, -62.0, 1.5, -15.0, -58.0, 1.2, -12.0, -68.0, 1.0]
        self.declare_parameter('pile_positions_flat', default_positions)
        
        flat_positions = self.get_parameter('pile_positions_flat').value
        self.pile_positions = []
        for i in range(0, len(flat_positions), 3):
            self.pile_positions.append([flat_positions[i], flat_positions[i+1], flat_positions[i+2]])
        
        self.current_radii = self.get_parameter('pile_radii').value.copy()
        self.bucket_collision_radius = self.get_parameter('bucket_collision_radius').value
        self.consumption_rate = self.get_parameter('consumption_rate').value
        self.min_radius = self.get_parameter('min_radius').value
        
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        
        self.joint_states_sub = self.create_subscription(
            JointState,
            '/joint_states',
            self.joint_states_callback,
            10
        )
        
        self.bucket_pose_sub = self.create_subscription(
            TransformStamped,
            '/bucket_pose',
            self.bucket_pose_callback,
            10
        )
        
        self.pile_level_pub = self.create_publisher(
            Float64MultiArray,
            '/material_pile_levels',
            10
        )
        
        self.total_material_pub = self.create_publisher(
            Float64,
            '/total_material',
            10
        )
        
        self.timer = self.create_timer(0.1, self.check_collision)
        
        self.bucket_position = [0.0, 0.0, 0.0]
        self.bucket_velocity = [0.0, 0.0, 0.0]
        self.last_bucket_position = [0.0, 0.0, 0.0]
        
        self.initial_total = sum(4/3 * math.pi * r**3 for r in self.current_radii)
        self.get_logger().info(f"料堆管理节点已启动，初始总物料量: {self.initial_total:.2f} m³")
    
    def joint_states_callback(self, msg):
        boom_idx = -1
        bucket_idx = -1
        for i, name in enumerate(msg.name):
            if name == 'boom_lift_joint':
                boom_idx = i
            elif name == 'bucket_tilt_joint':
                bucket_idx = i
        
        if boom_idx >= 0 and bucket_idx >= 0:
            boom_angle = msg.position[boom_idx]
            bucket_angle = msg.position[bucket_idx]
            
            boom_length = 2.8
            bucket_length = 1.5
            base_x = 2.5
            base_z = 0.8
            
            bucket_x = base_x + boom_length * math.cos(boom_angle) + bucket_length * math.cos(boom_angle + bucket_angle)
            bucket_z = base_z + boom_length * math.sin(boom_angle) + bucket_length * math.sin(boom_angle + bucket_angle)
            
            self.last_bucket_position = self.bucket_position.copy()
            self.bucket_position = [bucket_x, 0.0, bucket_z]
            
            dt = 0.1
            self.bucket_velocity = [
                (self.bucket_position[0] - self.last_bucket_position[0]) / dt,
                0.0,
                (self.bucket_position[2] - self.last_bucket_position[2]) / dt
            ]
    
    def bucket_pose_callback(self, msg):
        self.bucket_position = [
            msg.transform.translation.x,
            msg.transform.translation.y,
            msg.transform.translation.z
        ]
    
    def check_collision(self):
        consumed = False
        
        for i in range(len(self.pile_positions)):
            if self.current_radii[i] <= self.min_radius:
                continue
            
            pile_x, pile_y, pile_z = self.pile_positions[i]
            bucket_x, bucket_y, bucket_z = self.bucket_position
            
            dx = bucket_x - pile_x
            dy = bucket_y - pile_y
            dz = bucket_z - pile_z
            
            distance = math.sqrt(dx*dx + dy*dy + dz*dz)
            
            if distance < (self.current_radii[i] + self.bucket_collision_radius):
                velocity_magnitude = math.sqrt(
                    self.bucket_velocity[0]**2 + 
                    self.bucket_velocity[1]**2 + 
                    self.bucket_velocity[2]**2
                )
                
                if velocity_magnitude > 0.1:
                    consumption = self.consumption_rate * velocity_magnitude
                    self.current_radii[i] = max(self.min_radius, self.current_radii[i] - consumption)
                    consumed = True
                    self.get_logger().debug(f"料堆{i+1}被消耗，当前半径: {self.current_radii[i]:.2f}")
        
        if consumed:
            self.publish_pile_levels()
    
    def publish_pile_levels(self):
        levels = Float64MultiArray()
        levels.data = self.current_radii.copy()
        self.pile_level_pub.publish(levels)
        
        current_total = sum(4/3 * math.pi * r**3 for r in self.current_radii)
        percentage = (current_total / self.initial_total) * 100
        
        total_msg = Float64()
        total_msg.data = percentage
        self.total_material_pub.publish(total_msg)
        
        self.get_logger().info(f"物料剩余: {percentage:.1f}%")

def main(args=None):
    rclpy.init(args=args)
    node = MaterialPileManager()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
