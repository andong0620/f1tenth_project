#!/usr/bin/env python3
"""TEA 스캔을 EaiLidarTest(YDLIDAR Windows 프로그램)처럼 원형 눈금 위에 그린다.

    export ROS_DOMAIN_ID=2
    source /opt/ros/humble/setup.bash
    python3 tools/tea_view.py                         # /scan, 반경 자동
    python3 tools/tea_view.py --topic /scan_filtered --max 5
    python3 tools/tea_view.py --npz tea_1201.npz      # tea_check.py --save 로 저장한 스캔 재생 (ROS 없이)

화면
- 위쪽 = 라이다 정면(0°), 왼쪽 = +90° (REP-103). 차 정면 물체는 위, 왼쪽 물체는 왼쪽에 보여야 한다.
- 원 = 거리 눈금(m), 선 = 30° 간격. 점 색 = 거리. 회색 부채꼴 = TEA 사각(±150° 밖).
- 왼쪽 위: 주파수, 점 개수, 유효 비율, 가장 가까운 물체. 마우스를 올리면 그 위치의 각도·거리.
- 키: space 일시정지, s 화면 저장(png), q 종료.
"""
import argparse
import pathlib
import sys
import threading
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src' / 'perception'))
from perception.core import tea_check as tc  # noqa: E402


class Latest:
    """ROS 스레드와 그림 스레드가 공유하는 마지막 스캔."""

    def __init__(self):
        self.lock = threading.Lock()
        self.ranges = None
        self.angles = None
        self.frame_id = ''
        self.stamps = []

    def put(self, ranges, angles, frame_id):
        with self.lock:
            self.ranges, self.angles, self.frame_id = ranges, angles, frame_id
            self.stamps.append(time.monotonic())
            del self.stamps[:-41]

    def get(self):
        with self.lock:
            return self.ranges, self.angles, self.frame_id, list(self.stamps)


def start_ros(topic, latest):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import LaserScan

    class Sub(Node):
        def __init__(self):
            super().__init__('tea_view')
            self.create_subscription(LaserScan, topic, self.cb, qos_profile_sensor_data)

        def cb(self, msg):
            r = np.asarray(msg.ranges, dtype=float)
            latest.put(r, tc.scan_angles(msg.angle_min, msg.angle_increment, r.size), msg.header.frame_id)

    rclpy.init()
    node = Sub()
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    return node


def start_npz(path, latest):
    d = np.load(path, allow_pickle=False)
    frames, stamps, angles = d['ranges'], d['stamps'], d['angles']
    frame_id = str(d['frame_id']) if 'frame_id' in d else ''
    period = float(np.median(np.diff(stamps))) if len(stamps) > 1 else 0.05

    def play():
        while True:
            for f in frames:
                latest.put(np.asarray(f, dtype=float), angles, frame_id)
                time.sleep(period)

    threading.Thread(target=play, daemon=True).start()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--topic', default='/scan')
    ap.add_argument('--max', type=float, default=None, help='표시 반경 (m). 없으면 점에 맞춰 자동')
    ap.add_argument('--npz', default=None, help='저장한 스캔 재생 (ROS 없이)')
    ap.add_argument('--snapshot', default=None, help='창 없이 첫 화면을 png 로 저장하고 끝낸다')
    args = ap.parse_args()

    import matplotlib
    if args.snapshot:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    latest = Latest()
    if args.npz:
        start_npz(args.npz, latest)
        source = args.npz
    else:
        start_ros(args.topic, latest)
        source = args.topic

    plt.style.use('dark_background')
    fig = plt.figure(figsize=(8, 8), facecolor='#1e1e1e')
    try:
        fig.canvas.manager.set_window_title(f'TEA view - {source}')
    except Exception:
        pass
    ax = fig.add_subplot(projection='polar', facecolor='#1e1e1e')
    ax.set_theta_zero_location('N')      # 0° (정면) 이 위
    ax.set_theta_direction(1)            # 반시계 + → 왼쪽(+90°) 이 화면 왼쪽
    ax.set_thetagrids(range(0, 360, 30), [f'{a if a <= 180 else a - 360}°' for a in range(0, 360, 30)],
                      color='#aaaaaa', fontsize=9)
    ax.grid(color='#555555', linewidth=0.6)
    ax.tick_params(axis='y', colors='#aaaaaa', labelsize=8)
    blind = ax.bar(np.pi, 1.0, width=np.radians(360 - tc.FOV_DEG), bottom=0.0,
                   color='#444444', alpha=0.5, edgecolor='none')[0]
    sc = ax.scatter([], [], s=4, c=[], cmap='turbo', vmin=0.0, vmax=1.0)
    near = ax.plot([], [], 'o', ms=10, mfc='none', mec='#ff4040', mew=1.5)[0]
    near_ray = ax.plot([], [], '-', color='#ff4040', lw=0.8)[0]
    info = fig.text(0.02, 0.98, '', va='top', ha='left', family='monospace', fontsize=10, color='#e0e0e0')
    cursor = fig.text(0.02, 0.02, '', va='bottom', ha='left', family='monospace', fontsize=10, color='#ffd060')
    fig.text(0.98, 0.98, 'up = front 0°\nleft = +90°', va='top', ha='right', fontsize=9, color='#888888')
    state = {'paused': False, 'rmax': args.max or 3.0}

    def update(_):
        if state['paused']:
            return sc, near, near_ray, info
        r, a, frame_id, stamps = latest.get()
        if r is None:
            info.set_text(f'waiting for {source} ...\ncheck ROS_DOMAIN_ID and network')
            return sc, near, near_ray, info
        ok = tc.valid_mask(r)
        rr, aa = r[ok], a[ok]
        if args.max is None and rr.size:
            target = max(1.0, float(np.percentile(rr, 98)) * 1.1)
            state['rmax'] = 0.8 * state['rmax'] + 0.2 * target
        rmax = state['rmax']
        ax.set_rmax(rmax)
        blind.set_height(rmax)
        sc.set_offsets(np.column_stack([aa, rr]) if rr.size else np.empty((0, 2)))
        sc.set_array(np.clip(rr / rmax, 0, 1))
        hz, _, _ = tc.rate_stats(stamps)
        s = tc.summarize(r, a)
        deg, dist, n = tc.nearest_object(r, a, max_dist=min(rmax, 3.0))
        if np.isfinite(deg):
            near.set_data([np.radians(deg)], [dist])
            near_ray.set_data([0, np.radians(deg)], [0, dist])
            near_txt = f'{deg:+6.1f}°  {dist:5.2f} m'
        else:
            near.set_data([], [])
            near_ray.set_data([], [])
            near_txt = '-'
        info.set_text(
            f'Topic      {source}  ({frame_id})\n'
            f'Frequency  {hz:5.2f} Hz\n'
            f'Points     {s.beams}  (valid {ok.sum()})\n'
            f'Valid      {s.valid_ratio:4.0%} of ±150°  span {s.span_deg[0]:+.0f}~{s.span_deg[1]:+.0f}°\n'
            f'Resolution {s.resolution_deg:.3f}°\n'
            f'Nearest    {near_txt}')
        return sc, near, near_ray, info

    def on_move(ev):
        if ev.inaxes is ax and ev.xdata is not None:
            d = (np.degrees(ev.xdata) + 180) % 360 - 180
            cursor.set_text(f'Cursor  angle {d:+6.1f}°   distance {ev.ydata:5.2f} m')
            fig.canvas.draw_idle()

    def on_key(ev):
        if ev.key == ' ':
            state['paused'] = not state['paused']
        elif ev.key == 's':
            out = f'tea_view_{time.strftime("%m%d_%H%M%S")}.png'
            fig.savefig(out, facecolor=fig.get_facecolor())
            print('저장:', out)

    fig.canvas.mpl_connect('motion_notify_event', on_move)
    fig.canvas.mpl_connect('key_press_event', on_key)

    if args.snapshot:
        t0 = time.monotonic()
        while latest.get()[0] is None and time.monotonic() - t0 < 10:
            time.sleep(0.1)
        time.sleep(1.0)
        for _ in range(10):
            update(0)
        fig.savefig(args.snapshot, facecolor=fig.get_facecolor(), dpi=90)
        print('저장:', args.snapshot)
        return 0
    anim = FuncAnimation(fig, update, interval=100, blit=False, cache_frame_data=False)  # noqa: F841
    plt.show()
    return 0


if __name__ == '__main__':
    sys.exit(main())
