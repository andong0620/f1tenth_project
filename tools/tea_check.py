#!/usr/bin/env python3
"""YDLIDAR TEA 실차 점검 도구. 젯슨(Orin)에서 드라이버를 켠 뒤 실행한다.

    python3 tools/tea_check.py live                          # 1초마다 주기·빔 수·방향별 거리
    python3 tools/tea_check.py spec                          # 3초 모아 사양 판정 (주기, 분해능, 각도, 유효 비율)
    python3 tools/tea_check.py orient --expect 45            # 왼쪽 앞 45° 에 박스 → 방향(flip, yaw) 판정
    python3 tools/tea_check.py dist --expect-dist 1.00       # 정면 1.00 m 에 박스 → 거리 오차
    python3 tools/tea_check.py noise --seconds 10            # 차를 세워 두고 잡음 (사양 ±3 cm)
    python3 tools/tea_check.py all --expect 45 --save tea_check.npz   # 위를 순서대로, 원본 저장

    --topic /scan_filtered 로 팀 scan_filter 를 거친 결과도 같은 방법으로 본다 (방향 판정은 이쪽이 중요).
    --npz tea_check.npz 를 주면 ROS 없이 저장한 스캔으로 다시 판정한다 (노트북에서).

판정 근거와 계산은 src/perception/perception/core/tea_check.py 에 있다 (pytest 로 시험).
"""
import argparse
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'src' / 'perception'))
from perception.core import tea_check as tc  # noqa: E402

OK, NG = '✅', '❌'


# ── 판정 (ROS 와 무관) ────────────────────────────────────────────────────
def report_spec(frames, stamps, angles, freq, frame_id=None, expect_frame=None):
    s = tc.summarize(frames[-1], angles)
    hz, gap, missed = tc.rate_stats(stamps)
    print(f'\n[사양] {len(frames)}장, 빔 {s.beams}개 (300° 안 기대 {tc.expected_points(freq):.0f}개), '
          f'최대 간격 {gap * 1000:.0f} ms, 빠진 프레임 약 {missed}')
    items = tc.check_items(s, hz=hz, freq_hz=freq, frame_id=frame_id, expect_frame=expect_frame)
    for name, ok, msg in items:
        print(f'  {OK if ok else NG} {name:8s} {msg}')
    print('  방향별 거리 (m): ' + ', '.join(f'{k} {v:.2f}' for k, v in s.sectors.items()))
    return all(ok for _, ok, _ in items)


def report_orient(frames, angles, expect_deg, max_dist):
    found = [tc.nearest_object(f, angles, max_dist=max_dist) for f in frames]
    angs = np.array([f[0] for f in found])
    good = np.isfinite(angs)
    ang = float(np.median(angs[good])) if good.any() else float('nan')
    dist = float(np.median([f[1] for f, g in zip(found, good) if g])) if good.any() else float('nan')
    ok, msg = tc.judge_orientation(ang, expect_deg)
    print(f'\n[방향] 가장 가까운 물체: {ang:+.1f}°, {dist:.2f} m ({good.sum()}/{len(frames)}장에서 찾음)')
    print(f'  {OK if ok else NG} {msg}')
    return ok


def report_dist(frames, angles, expect_dist, half_deg=2.0):
    meds = np.array([tc.sector_median(f, angles, 0.0, half_deg) for f in frames])
    meds = meds[np.isfinite(meds)]
    if meds.size == 0:
        print(f'\n[거리] {NG} 정면 ±{half_deg}° 에 유효한 점이 없다')
        return False
    m, sd = float(np.median(meds)), float(np.std(meds))
    err = m - expect_dist
    ok = abs(err) <= tc.ACCURACY
    print(f'\n[거리] 정면 ±{half_deg}° 중앙값 {m:.3f} m (흔들림 {sd * 100:.1f} cm), 줄자 {expect_dist:.3f} m')
    print(f'  {OK if ok else NG} 오차 {err * 100:+.1f} cm (사양 ±3 cm). '
          '줄자는 TEA 중심(원통 축)에서 잰다. base_link 기준이면 여기에 후륜축→TEA 거리(약 0.27 m)를 더한 값이다')
    return ok


def report_noise(frames, angles):
    n = tc.noise_stats(np.stack(frames), angles=angles)
    ok = n['within_spec'] >= 0.9
    print(f'\n[잡음] {len(frames)}장, 빔 {n["beams_used"]}개 사용')
    print(f'  {OK if ok else NG} 빔별 표준편차 중앙값 {n["median_std"] * 100:.1f} cm, 95% {n["p95_std"] * 100:.1f} cm, '
          f'3 cm 이하 {n["within_spec"]:.0%}, 드롭아웃 {n["dropout"]:.1%}')
    if not ok:
        print('     차가 움직이지 않았는지, 사람이 시야 안에서 걷지 않았는지 확인한다. 유리·검은 물체는 잡음이 크다')
    return ok


def live_line(frames, stamps, angles):
    s = tc.summarize(frames[-1], angles)
    hz, _, _ = tc.rate_stats(stamps[-40:])
    obj = tc.nearest_object(frames[-1], angles)
    sec = s.sectors
    return (f'{hz:5.1f} Hz | 빔 {s.beams} | 유효 {s.valid_ratio:4.0%} {s.span_deg[0]:+4.0f}~{s.span_deg[1]:+4.0f}° | '
            f'앞 {sec["front"]:.2f} 왼 {sec["left"]:.2f} 오 {sec["right"]:.2f} | '
            f'가장 가까운 물체 {obj[0]:+6.1f}° {obj[1]:.2f} m')


def analyze(args, frames, stamps, angles, frame_id=None):
    results = {}
    expect_frame = args.expect_frame
    if args.mode in ('spec', 'all'):
        results['spec'] = report_spec(frames, stamps, angles, args.freq, frame_id, expect_frame)
    if args.mode in ('orient', 'all'):
        results['orient'] = report_orient(frames, angles, args.expect, args.max_dist)
    if args.mode == 'dist' or (args.mode == 'all' and args.expect_dist is not None):
        results['dist'] = report_dist(frames, angles, args.expect_dist)
    if args.mode in ('noise', 'all'):
        results['noise'] = report_noise(frames, angles)
    if results:
        print('\n결과: ' + '  '.join(f'{k} {OK if v else NG}' for k, v in results.items()))
    return all(results.values()) if results else True


# ── ROS ──────────────────────────────────────────────────────────────────
def collect_ros(args):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import LaserScan

    frames, stamps, meta = [], [], {}

    class Collector(Node):
        def __init__(self):
            super().__init__('tea_check')
            self.create_subscription(LaserScan, args.topic, self.cb, qos_profile_sensor_data)
            self.last_print = 0.0

        def cb(self, msg):
            now = time.monotonic()
            ranges = np.asarray(msg.ranges, dtype=float)
            if 'angles' not in meta or meta['angles'].size != ranges.size:
                meta['angles'] = tc.scan_angles(msg.angle_min, msg.angle_increment, ranges.size)
                meta['frame_id'] = msg.header.frame_id
                meta['header'] = (msg.angle_min, msg.angle_max, msg.angle_increment, msg.range_min, msg.range_max)
                frames.clear()
                stamps.clear()
            frames.append(ranges)
            stamps.append(now)
            if args.mode == 'live':
                del frames[:-2]
                del stamps[:-41]
                if now - self.last_print >= 1.0:
                    self.last_print = now
                    print(live_line(frames, stamps, meta['angles']), flush=True)

    rclpy.init()
    node = Collector()
    print(f'{args.topic} 구독 중 ... (도메인 ROS_DOMAIN_ID 를 드라이버와 같게. 끝내려면 Ctrl+C)', flush=True)
    t0 = time.monotonic()
    t_end = None                      # 첫 스캔이 온 뒤부터 args.seconds 동안 모은다
    warned = False
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.1)
            now = time.monotonic()
            if not stamps:
                if now - t0 > 5.0 and not warned:
                    warned = True
                    print(f'{NG} 5초 동안 {args.topic} 이 안 온다. tools/tea_net_check.sh 로 연결부터 본다',
                          flush=True)
                    if args.mode != 'live':
                        break
                continue
            if t_end is None:
                t_end = now + args.seconds
            if args.mode != 'live' and now >= t_end:
                break
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
    if meta:
        amin, amax, inc, rmin, rmax = meta['header']
        print(f'헤더: frame_id={meta["frame_id"]} angle {np.degrees(amin):+.1f}~{np.degrees(amax):+.1f}° '
              f'간격 {np.degrees(inc):.3f}° range {rmin:.2f}~{rmax:.1f} m')
    return frames, stamps, meta.get('angles'), meta.get('frame_id')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=['live', 'spec', 'orient', 'dist', 'noise', 'all'])
    ap.add_argument('--topic', default='/scan')
    ap.add_argument('--seconds', type=float, default=None, help='모으는 시간 (기본: spec 3, orient/dist 2, noise·all 10)')
    ap.add_argument('--freq', type=float, default=20.0, help='tea.yaml frequency')
    ap.add_argument('--expect', type=float, default=45.0, help='orient: 박스 방향 (°, 정면 0, 왼쪽 +)')
    ap.add_argument('--max-dist', type=float, default=2.0, help='orient: 이 거리 안에서 가장 가까운 물체')
    ap.add_argument('--expect-dist', type=float, default=None, help='dist: 줄자로 잰 TEA 중심 → 박스 거리 (m)')
    ap.add_argument('--expect-frame', default=None, help='frame_id 확인 (드라이버 laser_frame, 필터 뒤 laser)')
    ap.add_argument('--save', default=None, help='모은 스캔을 npz 로 저장')
    ap.add_argument('--npz', default=None, help='ROS 없이 저장한 npz 로 판정')
    args = ap.parse_args()
    if args.mode == 'dist' and args.expect_dist is None:
        ap.error('dist 는 --expect-dist 가 필요하다')
    if args.seconds is None:
        args.seconds = {'spec': 3.0, 'orient': 2.0, 'dist': 2.0}.get(args.mode, 10.0)

    if args.npz:
        d = np.load(args.npz, allow_pickle=False)
        frames, stamps, angles = list(d['ranges']), d['stamps'], d['angles']
        frame_id = str(d['frame_id']) if 'frame_id' in d else None
    else:
        frames, stamps, angles, frame_id = collect_ros(args)
        if args.mode == 'live':
            return 0
    if not frames:
        print(f'{NG} 스캔을 하나도 못 받았다')
        return 1
    if args.save:
        np.savez_compressed(args.save, ranges=np.stack(frames), stamps=np.asarray(stamps),
                            angles=angles, frame_id=frame_id or '')
        print(f'저장: {args.save} ({len(frames)}장)')
    return 0 if analyze(args, frames, np.asarray(stamps), angles, frame_id) else 1


if __name__ == '__main__':
    sys.exit(main())
