"""rosbag2 한 개에서 주행 분석용 토픽을 뽑아 JSON 으로 저장한다 (ROS 없이 rosbags 로 읽음).

사용: python3 tools/bag_extract.py <bag 폴더> <out.json>
뽑는 것: /mode, /drive, /drive_wall, /drive_gap, /drive_lane, /odom, /joy, /scan_filtered(정면 최소 거리·유효 빔 비율),
        VESC 명령(erpm, servo), /sensors/imu(z 각속도, deg/s, 왼쪽 +), /teleop
1203_1554 분석(docs/log/1203.md)에 쓴 스크립트.
"""
import sys, json, numpy as np
from pathlib import Path
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore, get_types_from_msg
ts = get_typestore(Stores.ROS2_HUMBLE); t = {}
t.update(get_types_from_msg("float32 steering_angle\nfloat32 steering_angle_velocity\nfloat32 speed\nfloat32 acceleration\nfloat32 jerk", "ackermann_msgs/msg/AckermannDrive"))
t.update(get_types_from_msg("std_msgs/Header header\nackermann_msgs/AckermannDrive drive", "ackermann_msgs/msg/AckermannDriveStamped"))
t.update(get_types_from_msg("geometry_msgs/Vector3 ypr\ngeometry_msgs/Vector3 linear_acceleration\ngeometry_msgs/Vector3 angular_velocity\ngeometry_msgs/Vector3 compass\ngeometry_msgs/Quaternion orientation", "vesc_msgs/msg/VescImu"))
t.update(get_types_from_msg("std_msgs/Header header\nvesc_msgs/VescImu imu", "vesc_msgs/msg/VescImuStamped"))
ts.register(t)
bag = Path(sys.argv[1]); D = {k: [] for k in ('mode','drive','dw','dg','dl','odom','joy','scan','erpm','servo','imu','teleop')}
want = {'/mode':'mode','/drive':'drive','/drive_wall':'dw','/drive_gap':'dg','/drive_lane':'dl','/odom':'odom','/joy':'joy',
        '/scan_filtered':'scan','/commands/motor/speed':'erpm','/commands/servo/position':'servo','/sensors/imu':'imu','/teleop':'teleop'}
with AnyReader([bag], default_typestore=ts) as r:
    t0 = r.start_time
    conns = [c for c in r.connections if c.topic in want]
    for c, tt, raw in r.messages(connections=conns):
        k = want[c.topic]; m = r.deserialize(raw, c.msgtype); T = (tt - t0) / 1e9
        if k == 'mode': D[k].append((T, m.data))
        elif k in ('drive','dw','dg','dl','teleop'): D[k].append((T, m.drive.speed, m.drive.steering_angle))
        elif k == 'odom': D[k].append((T, m.twist.twist.linear.x, m.twist.twist.angular.z))
        elif k == 'joy': D[k].append((T, int(m.buttons[5]) if len(m.buttons) > 5 else 0, int(m.buttons[4]) if len(m.buttons) > 4 else 0))
        elif k in ('erpm','servo'): D[k].append((T, m.data))
        elif k == 'imu': D[k].append((T, m.imu.angular_velocity.z))
        elif k == 'scan':
            rg = np.asarray(m.ranges, float); a = m.angle_min + m.angle_increment*np.arange(len(rg))
            ok = np.isfinite(rg) & (rg > m.range_min) & (rg < m.range_max)
            f = ok & (np.abs(a) < np.radians(10)); fv = ok & (np.abs(a) < np.radians(60))
            D[k].append((T, float(rg[f].min()) if f.any() else np.nan, float(fv.sum()/max(1,(np.abs(a)<np.radians(60)).sum()))))
json.dump(D, open(sys.argv[2], 'w'))
print({k: len(v) for k, v in D.items()})
