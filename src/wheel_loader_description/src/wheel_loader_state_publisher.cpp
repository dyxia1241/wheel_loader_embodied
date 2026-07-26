#include <cmath>
#include <algorithm>
#include <array>
#include <functional>
#include <limits>
#include <string>

#include <rclcpp/rclcpp.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>

class WheelLoaderStatePublisher : public rclcpp::Node
{
public:
  WheelLoaderStatePublisher()
  : Node("wheel_loader_state_publisher")
  {
    odom_sub_ = this->create_subscription<nav_msgs::msg::Odometry>(
      "/model/wheel_loader/odometry",
      rclcpp::SensorDataQoS(),
      std::bind(&WheelLoaderStatePublisher::odom_callback, this, std::placeholders::_1));

    odom_pub_ = this->create_publisher<nav_msgs::msg::Odometry>(
      "/wheel_loader/odom", 10);

    state_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>(
      "/wheel_loader/articulation_state", 10);

    bucket_state_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>(
      "/wheel_loader/bucket_state", 10);

    joint_state_sub_ = this->create_subscription<sensor_msgs::msg::JointState>(
      "/joint_states",
      10,
      std::bind(&WheelLoaderStatePublisher::joint_state_callback, this, std::placeholders::_1));

    RCLCPP_INFO(this->get_logger(), "铰接点定位状态发布节点已启动");
    RCLCPP_INFO(this->get_logger(), "输入: /model/wheel_loader/odometry");
    RCLCPP_INFO(this->get_logger(), "输入: /joint_states");
    RCLCPP_INFO(this->get_logger(), "输出: /wheel_loader/odom");
    RCLCPP_INFO(this->get_logger(), "输出: /wheel_loader/articulation_state = [x, y, z, theta, vx, vy, vz, wz]");
    RCLCPP_INFO(this->get_logger(), "输出: /wheel_loader/bucket_state = [height, articulation, rear_left(x,y,z), rear_right(x,y,z), front_left(x,y,z), front_right(x,y,z)]");
  }

private:
  struct Vec3
  {
    double x;
    double y;
    double z;
  };

  static double quaternion_to_yaw(
    const double x,
    const double y,
    const double z,
    const double w)
  {
    const double siny_cosp = 2.0 * (w * z + x * y);
    const double cosy_cosp = 1.0 - 2.0 * (y * y + z * z);
    return std::atan2(siny_cosp, cosy_cosp);
  }

  static Vec3 rotate_z(const Vec3 & p, const double angle)
  {
    const double c = std::cos(angle);
    const double s = std::sin(angle);
    return Vec3{
      c * p.x - s * p.y,
      s * p.x + c * p.y,
      p.z
    };
  }

  static Vec3 rotate_y(const Vec3 & p, const double angle)
  {
    const double c = std::cos(angle);
    const double s = std::sin(angle);
    return Vec3{
      c * p.x + s * p.z,
      p.y,
      -s * p.x + c * p.z
    };
  }

  static Vec3 add(const Vec3 & a, const Vec3 & b)
  {
    return Vec3{a.x + b.x, a.y + b.y, a.z + b.z};
  }

  static double get_joint_position(
    const sensor_msgs::msg::JointState::SharedPtr msg,
    const std::string & joint_name,
    const double default_value)
  {
    for (size_t i = 0; i < msg->name.size(); ++i) {
      if (msg->name[i] == joint_name && i < msg->position.size()) {
        return msg->position[i];
      }
    }
    return default_value;
  }

  void odom_callback(const nav_msgs::msg::Odometry::SharedPtr msg)
  {
    nav_msgs::msg::Odometry odom_msg = *msg;

    // 明确坐标系语义：
    // base_link = 中央铰接点；
    // +X = 从后轮中心指向铰接点并继续指向前车体；
    // +Y = 车辆左侧；
    // theta = base_link 绕 odom 坐标系 +Z 轴的航向角。
    odom_msg.header.frame_id = "odom";
    odom_msg.child_frame_id = "base_link";
    odom_pub_->publish(odom_msg);

    const auto & p = odom_msg.pose.pose.position;
    const auto & q = odom_msg.pose.pose.orientation;
    const auto & linear = odom_msg.twist.twist.linear;
    const auto & angular = odom_msg.twist.twist.angular;

    base_link_world_z_ = p.z;
    const double theta = quaternion_to_yaw(q.x, q.y, q.z, q.w);

    std_msgs::msg::Float64MultiArray state_msg;
    state_msg.data = {
      p.x,
      p.y,
      p.z,
      theta,
      linear.x,
      linear.y,
      linear.z,
      angular.z
    };

    state_pub_->publish(state_msg);
  }

  void joint_state_callback(const sensor_msgs::msg::JointState::SharedPtr msg)
  {
    articulation_angle_ = get_joint_position(msg, "articulation_joint", articulation_angle_);
    boom_angle_ = get_joint_position(msg, "boom_lift_joint", boom_angle_);
    bucket_angle_ = get_joint_position(msg, "bucket_tilt_joint", bucket_angle_);

    publish_bucket_state();
  }

  Vec3 bucket_point_to_base(const Vec3 & point_in_bucket) const
  {
    // URDF 运动链：
    // base_link
    //   -> articulation_joint: xyz = (1.5, 0, 0), axis = Z
    //   -> front_chassis_link
    //   -> boom_lift_joint: xyz = (1.0, 0, 0.8), axis = Y
    //   -> boom_link
    //   -> bucket_tilt_joint: xyz = (2.8, 0, 0), axis = Y
    //   -> bucket_link
    constexpr Vec3 base_to_front_joint{1.5, 0.0, 0.0};
    constexpr Vec3 front_to_boom_joint{1.0, 0.0, 0.8};
    constexpr Vec3 boom_to_bucket_joint{2.8, 0.0, 0.0};

    const Vec3 point_after_bucket = rotate_y(point_in_bucket, bucket_angle_);
    const Vec3 point_in_boom = add(boom_to_bucket_joint, point_after_bucket);
    const Vec3 point_after_boom = rotate_y(point_in_boom, boom_angle_);
    const Vec3 point_in_front = add(front_to_boom_joint, point_after_boom);
    const Vec3 point_after_articulation = rotate_z(point_in_front, articulation_angle_);

    return add(base_to_front_joint, point_after_articulation);
  }

  void publish_bucket_state()
  {
    // 铲斗几何参数来自 urdf/boom.xacro：
    // bucket_length = 1.5, bucket_width = 1.8, bucket_height = 0.8
    // 铲斗主体 visual 原点为 (0.75, 0, -0.1)。
    // 因此上表面四角点在 bucket_link 下为：
    // rear_left  = (0.0, +0.9, +0.3)
    // rear_right = (0.0, -0.9, +0.3)
    // front_left = (1.5, +0.9, +0.3)
    // front_right= (1.5, -0.9, +0.3)
    constexpr double bucket_length = 1.5;
    constexpr double bucket_half_width = 0.9;
    constexpr double bucket_top_z = 0.3;
    constexpr double bucket_bottom_z = -0.5;

    const std::array<Vec3, 4> upper_corners_in_bucket = {
      Vec3{0.0, +bucket_half_width, bucket_top_z},
      Vec3{0.0, -bucket_half_width, bucket_top_z},
      Vec3{bucket_length, +bucket_half_width, bucket_top_z},
      Vec3{bucket_length, -bucket_half_width, bucket_top_z}
    };

    const std::array<Vec3, 4> lower_corners_in_bucket = {
      Vec3{0.0, +bucket_half_width, bucket_bottom_z},
      Vec3{0.0, -bucket_half_width, bucket_bottom_z},
      Vec3{bucket_length, +bucket_half_width, bucket_bottom_z},
      Vec3{bucket_length, -bucket_half_width, bucket_bottom_z}
    };

    std::array<Vec3, 4> upper_corners_in_base{};
    std::array<Vec3, 4> lower_corners_in_base{};

    for (size_t i = 0; i < 4; ++i) {
      upper_corners_in_base[i] = bucket_point_to_base(upper_corners_in_bucket[i]);
      lower_corners_in_base[i] = bucket_point_to_base(lower_corners_in_bucket[i]);
    }

    double min_bucket_world_z = std::numeric_limits<double>::infinity();
    for (const auto & corner : lower_corners_in_base) {
      // Gazebo 地面高度默认为 world/odom 的 z=0。
      // base_link 的世界 z 来自 /model/wheel_loader/odometry。
      min_bucket_world_z = std::min(min_bucket_world_z, base_link_world_z_ + corner.z);
    }

    std_msgs::msg::Float64MultiArray bucket_state_msg;
    bucket_state_msg.data.reserve(14);
    bucket_state_msg.data.push_back(min_bucket_world_z);
    bucket_state_msg.data.push_back(articulation_angle_);

    for (const auto & corner : upper_corners_in_base) {
      bucket_state_msg.data.push_back(corner.x);
      bucket_state_msg.data.push_back(corner.y);
      bucket_state_msg.data.push_back(corner.z);
    }

    bucket_state_pub_->publish(bucket_state_msg);
  }

  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_state_sub_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub_;
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr state_pub_;
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr bucket_state_pub_;

  double base_link_world_z_{0.8};
  double articulation_angle_{0.0};
  double boom_angle_{0.0};
  double bucket_angle_{0.0};
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<WheelLoaderStatePublisher>());
  rclcpp::shutdown();
  return 0;
}
