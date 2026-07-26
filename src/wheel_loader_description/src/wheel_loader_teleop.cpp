/**
 * @file wheel_loader_teleop.cpp
 * @brief 轮式装载机键盘遥控节点
 *
 * 控制说明：
 *   W/S - 前进/后退
 *   A/D - 左转/右转（中央铰接转向）
 *   Q/E - 大臂举升/下降
 *   Z/C - 铲斗翻转/回正
 *   X   - 停止所有运动
 *   按 Ctrl+C 退出
 */

#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <termios.h>
#include <unistd.h>
#include <fcntl.h>
#include <cmath>

class WheelLoaderTeleop : public rclcpp::Node
{
public:
  WheelLoaderTeleop()
  : Node("wheel_loader_teleop"),
    wheel_speed_(0.0),
    articulation_angle_(0.0),
    boom_angle_(0.0),
    bucket_angle_(0.0),
    max_wheel_speed_(5.0),
    max_articulation_angle_(0.52),
    max_boom_angle_(0.96),
    min_boom_angle_(-0.17),
    max_bucket_angle_(0.79),
    min_bucket_angle_(-1.05)
  {
    // 创建发布器
    wheel_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>(
      "/wheel_velocity_controller/commands", 10);
    articulation_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>(
      "/articulation_position_controller/commands", 10);
    boom_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>(
      "/boom_position_controller/commands", 10);
    bucket_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>(
      "/bucket_position_controller/commands", 10);

    // 创建定时器，50Hz 发布控制指令
    timer_ = this->create_wall_timer(
      std::chrono::milliseconds(20),
      std::bind(&WheelLoaderTeleop::timer_callback, this));

    // 打印控制说明
    RCLCPP_INFO(this->get_logger(), "========================================");
    RCLCPP_INFO(this->get_logger(), "  轮式装载机键盘遥控节点已启动");
    RCLCPP_INFO(this->get_logger(), "========================================");
    RCLCPP_INFO(this->get_logger(), "  W/S - 前进/后退");
    RCLCPP_INFO(this->get_logger(), "  A/D - 左转/右转（铰接转向）");
    RCLCPP_INFO(this->get_logger(), "  Q/E - 大臂举升/下降");
    RCLCPP_INFO(this->get_logger(), "  Z/C - 铲斗翻转/回正");
    RCLCPP_INFO(this->get_logger(), "  X   - 停止所有运动");
    RCLCPP_INFO(this->get_logger(), "========================================");

    // 初始化终端
    init_terminal();
  }

  ~WheelLoaderTeleop()
  {
    restore_terminal();
  }

private:
  void init_terminal()
  {
    struct termios tty;
    tcgetattr(STDIN_FILENO, &tty);
    orig_tty_ = tty;
    tty.c_lflag &= ~(ICANON | ECHO);
    tcsetattr(STDIN_FILENO, TCSANOW, &tty);

    // 设置非阻塞输入
    int flags = fcntl(STDIN_FILENO, F_GETFL, 0);
    fcntl(STDIN_FILENO, F_SETFL, flags | O_NONBLOCK);
  }

  void restore_terminal()
  {
    tcsetattr(STDIN_FILENO, TCSANOW, &orig_tty_);
  }

  char read_key()
  {
    char c = 0;
    if (read(STDIN_FILENO, &c, 1) < 0) {
      c = 0;
    }
    return c;
  }

  void process_input()
  {
    char key = read_key();
    if (key == 0) return;

    const double wheel_step = 0.5;
    const double articulation_step = 0.05;
    const double boom_step = 0.03;
    const double bucket_step = 0.03;

    switch (key) {
      case 'w':
      case 'W':
        wheel_speed_ += wheel_step;
        if (wheel_speed_ > max_wheel_speed_) wheel_speed_ = max_wheel_speed_;
        RCLCPP_INFO(this->get_logger(), "前进速度: %.2f rad/s", wheel_speed_);
        break;
      case 's':
      case 'S':
        wheel_speed_ -= wheel_step;
        if (wheel_speed_ < -max_wheel_speed_) wheel_speed_ = -max_wheel_speed_;
        RCLCPP_INFO(this->get_logger(), "后退速度: %.2f rad/s", wheel_speed_);
        break;
      case 'a':
      case 'A':
        articulation_angle_ += articulation_step;
        if (articulation_angle_ > max_articulation_angle_) articulation_angle_ = max_articulation_angle_;
        RCLCPP_INFO(this->get_logger(), "左转角度: %.2f rad", articulation_angle_);
        break;
      case 'd':
      case 'D':
        articulation_angle_ -= articulation_step;
        if (articulation_angle_ < -max_articulation_angle_) articulation_angle_ = -max_articulation_angle_;
        RCLCPP_INFO(this->get_logger(), "右转角度: %.2f rad", articulation_angle_);
        break;
      case 'q':
      case 'Q':
        boom_angle_ += boom_step;
        if (boom_angle_ > max_boom_angle_) boom_angle_ = max_boom_angle_;
        RCLCPP_INFO(this->get_logger(), "大臂举升: %.2f rad", boom_angle_);
        break;
      case 'e':
      case 'E':
        boom_angle_ -= boom_step;
        if (boom_angle_ < min_boom_angle_) boom_angle_ = min_boom_angle_;
        RCLCPP_INFO(this->get_logger(), "大臂下降: %.2f rad", boom_angle_);
        break;
      case 'z':
      case 'Z':
        bucket_angle_ += bucket_step;
        if (bucket_angle_ > max_bucket_angle_) bucket_angle_ = max_bucket_angle_;
        RCLCPP_INFO(this->get_logger(), "铲斗翻转: %.2f rad", bucket_angle_);
        break;
      case 'c':
      case 'C':
        bucket_angle_ -= bucket_step;
        if (bucket_angle_ < min_bucket_angle_) bucket_angle_ = min_bucket_angle_;
        RCLCPP_INFO(this->get_logger(), "铲斗回正: %.2f rad", bucket_angle_);
        break;
      case 'x':
      case 'X':
        wheel_speed_ = 0.0;
        RCLCPP_INFO(this->get_logger(), "所有运动已停止");
        break;
      default:
        break;
    }
  }

  void timer_callback()
  {
    process_input();

    // 发布四轮速度指令 [front_left, front_right, rear_left, rear_right]
    auto wheel_msg = std_msgs::msg::Float64MultiArray();
    wheel_msg.data = {wheel_speed_, wheel_speed_, wheel_speed_, wheel_speed_};
    wheel_pub_->publish(wheel_msg);

    // 发布铰接转向角度
    auto articulation_msg = std_msgs::msg::Float64MultiArray();
    articulation_msg.data = {articulation_angle_};
    articulation_pub_->publish(articulation_msg);

    // 发布大臂举升角度
    auto boom_msg = std_msgs::msg::Float64MultiArray();
    boom_msg.data = {boom_angle_};
    boom_pub_->publish(boom_msg);

    // 发布铲斗翻转角度
    auto bucket_msg = std_msgs::msg::Float64MultiArray();
    bucket_msg.data = {bucket_angle_};
    bucket_pub_->publish(bucket_msg);
  }

  // 发布器
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr wheel_pub_;
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr articulation_pub_;
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr boom_pub_;
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr bucket_pub_;

  // 定时器
  rclcpp::TimerBase::SharedPtr timer_;

  // 控制状态
  double wheel_speed_;
  double articulation_angle_;
  double boom_angle_;
  double bucket_angle_;

  // 限制值
  const double max_wheel_speed_;
  const double max_articulation_angle_;
  const double max_boom_angle_;
  const double min_boom_angle_;
  const double max_bucket_angle_;
  const double min_bucket_angle_;

  // 终端设置
  struct termios orig_tty_;
};

int main(int argc, char * argv[])
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<WheelLoaderTeleop>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
