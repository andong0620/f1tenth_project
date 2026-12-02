"""(팀 레포 이식용 초안, 이 레포에서는 실행하지 않는다) /scan_filtered → /path_dwa.

팀 레포 repackage 브랜치의 gap_planner_node.py 와 같은 모양이다. 옮기는 순서는 docs/dwa.md 의 "팀 레포로 옮기기".
- 알고리즘: local_planner/core/dwa.py 의 plan_dwa (이 레포 src/control/control/core/dwa.py 를 그대로 복사)
- 출력: LocalPath (목표점 하나). gap_follow(control) 가 pure pursuit 으로 따라가면 고른 원호와 같은 곡률이 된다.
- /odom 속도는 지연 구간 길이에 쓴다. 지난 조향은 이 노드가 고른 값을 기억한다.
- goal(어디로 가야 하는지)은 아직 None. wall_planner 의 corridor_heading 을 받아 쓰려면 토픽 약속부터 정한다.
"""
import numpy as np
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

from local_planner.core.dwa import DwaParams, plan_dwa
from local_planner.ros_utils import make_path
from msgs.msg import LocalPath
from perception.ros_utils import load_params, scan_to_numpy, spin_node


class DwaPlannerNode(Node):

    def __init__(self):
        super().__init__('dwa_planner', automatically_declare_parameters_from_overrides=True)
        self.p = load_params(self, DwaParams)
        self.speed = None
        self.prev_steer = 0.0
        self.pub = self.create_publisher(LocalPath, '/path_dwa', 10)
        self.create_subscription(LaserScan, '/scan_filtered', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)

    def on_odom(self, msg):
        self.speed = msg.twist.twist.linear.x

    def on_scan(self, msg):
        ranges, angles = scan_to_numpy(msg)
        valid, xs, ys, clearance = plan_dwa(ranges, angles, self.p, self.prev_steer, self.speed)
        if valid:  # 목표점 → 조향 (pure pursuit) 으로 지난 조향을 기억
            x, y = xs[0], ys[0]
            self.prev_steer = float(np.arctan(self.p.wheelbase * 2.0 * y / (x * x + y * y)))
        self.pub.publish(make_path(msg.header, valid, xs, ys, clearance))


def main():
    spin_node(DwaPlannerNode)


if __name__ == '__main__':
    main()
