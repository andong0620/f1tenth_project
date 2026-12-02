"""(팀 레포 이식용 초안. 이 레포·작업 PC 에는 ROS 가 없어 실행해 보지 못했다) /scan_filtered → /path_dwa.

DWA + 코스 기억. 팀 레포 repackage 의 gap_planner_node.py 와 같은 모양이다. 옮기는 순서는 docs/dwa.md.
- core: local_planner/core/dwa.py (plan_dwa), local_planner/core/course.py (코스 기억)
- 출력: LocalPath (목표점 하나). gap_follow(control) 가 pure pursuit 으로 따라가면 고른 원호와 같은 곡률이 된다.
- 코스 기억 입력
  · /odom 의 linear.x: 이동 거리. (angular.z 는 서보 명령으로 계산한 값이라 쓰지 않는다)
  · 자이로: /sensors/imu (vesc_msgs/VescImuStamped). 단위·부호·바이어스는 실차에서 확인한다 (gyro_scale, gyro_bias).
    1201 bag 뷰어 기준: z 축, 정지 구간 바이어스 약 −0.12 °/s, 지연 약 0.14 s.
  · /mode: LANE → WALL 로 바뀌는 순간(카메라 구간 → 덕트) 코스 기억을 처음부터 다시 맞춘다.
- 실행 전 확인할 것: VescImuStamped 필드 이름(msg.imu.angular_velocity.z), 자이로 단위(deg/s 인지),
  course.yaml 의 legs 를 시연 트랙에서 잰 값으로, 진행 방향(ccw/cw) 선택.
"""
import math

import numpy as np
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from vesc_msgs.msg import VescImuStamped

from local_planner.core import course as C
from local_planner.core.dwa import DwaParams, plan_dwa
from local_planner.ros_utils import make_path
from msgs.msg import LocalPath
from perception.ros_utils import load_params, scan_to_numpy, spin_node


class DwaPlannerNode(Node):

    def __init__(self):
        super().__init__('dwa_planner', automatically_declare_parameters_from_overrides=True)
        self.p = load_params(self, DwaParams)
        self.cp = load_params(self, C.CourseParams)
        legs = self.get_parameter('legs').value          # [길이, 각, 폭, 길이, 각, 폭, ...] 평평한 목록
        self.course = C.course_from_legs(np.reshape(legs, (-1, 3)).tolist()) if legs else None
        self.use_memory = bool(self.get_parameter('use_memory').value) and self.course is not None
        self.gyro_scale = math.radians(self.get_parameter('gyro_scale_deg').value)
        self.gyro_bias = self.get_parameter('gyro_bias').value
        self.mem, self.mode, self.want_reset = C.CourseState(), '', False
        self.speed, self.ds, self.dyaw, self.t_imu = None, 0.0, 0.0, None
        self.t_odom, self.prev_steer = None, 0.0
        self.pub = self.create_publisher(LocalPath, '/path_dwa', 10)
        self.create_subscription(LaserScan, '/scan_filtered', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        self.create_subscription(VescImuStamped, '/sensors/imu', self.on_imu, qos_profile_sensor_data)
        self.create_subscription(String, '/mode', self.on_mode, 10)

    def stamp(self, msg):
        return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def on_odom(self, msg):
        t = self.stamp(msg)
        self.speed = msg.twist.twist.linear.x
        if self.t_odom is not None:
            self.ds += self.speed * (t - self.t_odom)
        self.t_odom = t

    def on_imu(self, msg):
        t = self.stamp(msg)
        if self.t_imu is not None:
            self.dyaw += (msg.imu.angular_velocity.z - self.gyro_bias) * self.gyro_scale * (t - self.t_imu)
        self.t_imu = t

    def on_mode(self, msg):
        if self.mode == 'LANE' and msg.data == 'WALL':   # 덕트 입구: 다시 맞춘다
            self.want_reset = True
        self.mode = msg.data

    def on_scan(self, msg):
        ranges, angles = scan_to_numpy(msg)
        goal = None
        if self.use_memory:
            wall = C.corridor_pose(ranges, angles, self.p.lidar_x)
            if self.want_reset:
                self.mem = C.course_reset(self.course, *((wall[0], wall[2]) if wall else (0.0, 0.0)))
                self.want_reset = False
            else:
                self.mem = C.course_step(self.mem, self.course, self.ds, self.dyaw, wall, self.cp)
                self.mem = C.course_corner_fix(self.mem, self.course, ranges, angles, self.p.lidar_x, p=self.cp)
            self.ds = self.dyaw = 0.0
            goal = C.course_goal(self.mem, self.course, self.cp)
        valid, xs, ys, clearance = plan_dwa(ranges, angles, self.p, self.prev_steer, self.speed, goal=goal)
        if valid:  # 목표점 → 조향 (pure pursuit) 으로 지난 조향을 기억
            x, y = xs[0], ys[0]
            self.prev_steer = float(np.arctan(self.p.wheelbase * 2.0 * y / (x * x + y * y)))
        self.pub.publish(make_path(msg.header, valid, xs, ys, clearance))


def main():
    spin_node(DwaPlannerNode)


if __name__ == '__main__':
    main()
