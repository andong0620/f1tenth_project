"""12/1 실차에서 차가 갇힌 "넓어진 코너 + 박스" 구간을 재현해 gap 과 dwa 를 비교한다. ROS·f1sim 불필요.

트랙 모양은 1201_2024 bag(11~23 s)의 라이다 점을 odom+자이로로 쌓은 지도에서 손으로 땄다 (좌표 m).
- 서쪽에서 오는 통로(폭 약 1.05 m)가 x ≈ 2.3 부터 바깥쪽(남쪽)으로 크게 움푹 넓어지고,
  안쪽 모서리 (4.4, -0.6) 에서 북쪽 통로(폭 약 1.2 m)로 꺾인다. 움푹한 곳 안 (3.45, -1.5) 에 박스.
- east  : 2024 방향. 동쪽으로 와서 왼쪽으로 꺾는다 (왼쪽 20°). 실차는 통과했다.
- south : 2025 방향. 남쪽으로 내려와 오른쪽으로 꺾는다 (오른쪽 13°). 실차는 박스 쪽으로 들어가 갇혔다.

차와 센서는 실차 값에 맞췄다.
- 자전거 모델, 축간 0.323 m, 조향 왼쪽 20° / 오른쪽 13°, 조향 변화율 180°/s, 명령 지연 0.25 s
- LiDAR 는 후륜축 0.27 m 앞, 300° / 0.24°, 거리 잡음 2 cm
- --dropout duct: 검은 덕트처럼 멀수록 빔이 빠진다 (0.8 m 안 25 %, 1.4 m 밖 95 %. 1201_2018 전방 유효 27 % 와 비슷)

    python sim/pocket_sim.py                       # 두 방향 × 출발 위치 3곳 × 드롭아웃 3종, 표 출력
    python sim/pocket_sim.py --plot docs/dwa_pocket.png
"""
import argparse
import pathlib
import sys

import numpy as np
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src' / 'perception'), str(ROOT / 'src' / 'control')]
from control.core.dwa import DwaParams, follow_dwa  # noqa: E402
from control.core.gap import GapParams, follow_gap  # noqa: E402
from perception.core.synth import beam_angles, raycast  # noqa: E402

# ---- 트랙 (1201_2024 지도에서 딴 꼭짓점)
INNER = [(-1.0, 0.45), (2.3, 0.40), (4.25, -0.62), (4.45, -0.45), (4.50, 3.0)]
OUTER = [(-1.0, -0.55), (2.3, -0.65), (2.75, -1.35), (3.35, -2.55), (4.0, -2.42),
         (5.0, -1.95), (5.65, -1.6), (5.75, -1.0), (5.75, 3.0)]
BOX = (3.45, -1.52, 0.32, 0.18)  # 중심 x, y, 크기 x, y
# 통로 가운데 선 (움푹한 곳은 빼고). dwa+route 가 "어디로 가야 하는지"로 쓴다 (east 방향 순서).
# 실차에서는 이 자리에 팀 wall.corridor_heading, 코너 방향, 또는 트랙 경로가 들어간다.
CENTER = [(-1.0, -0.05), (2.3, -0.12), (3.55, -0.85), (4.55, -1.15), (5.12, -0.55), (5.12, 3.0)]
STARTS = {  # (x, y, yaw) 과 도착 판정
    'east': ((-0.6, -0.05, 0.0), lambda x, y: y > 1.8 and x > 4.4),
    'south': ((5.12, 2.4, -np.pi / 2), lambda x, y: x < 0.0),
}
SIDE = {'east': (0.0, 1.0), 'south': (1.0, 0.0)}  # 출발 위치를 옆으로 옮길 방향 (단위 벡터)


def polyline(pts):
    return [[*pts[i], *pts[i + 1]] for i in range(len(pts) - 1)]


def build_world(with_box=True):
    segs = polyline(INNER) + polyline(OUTER)
    if with_box:
        cx, cy, sx, sy = BOX
        x0, x1, y0, y1 = cx - sx / 2, cx + sx / 2, cy - sy / 2, cy + sy / 2
        segs += polyline([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)])
    return np.asarray(segs, dtype=float)


def scan_from(world, x, y, yaw, lidar_x, angles, noise, dropout, rng):
    lx, ly = x + lidar_x * np.cos(yaw), y + lidar_x * np.sin(yaw)
    c, s = np.cos(-yaw), np.sin(-yaw)
    px, py = world[:, [0, 2]] - lx, world[:, [1, 3]] - ly
    local = np.stack([c * px[:, 0] - s * py[:, 0], s * px[:, 0] + c * py[:, 0],
                      c * px[:, 1] - s * py[:, 1], s * px[:, 1] + c * py[:, 1]], axis=1)
    r = raycast(angles, local, max_range=12.0)
    if noise > 0:
        r = r + rng.normal(0.0, noise, r.size)
    if dropout == 'light':
        r[rng.random(r.size) < 0.2] = np.nan
    elif dropout == 'duct':
        p = 0.25 + 0.70 * np.clip((np.nan_to_num(r, nan=9.0) - 0.8) / 0.6, 0.0, 1.0)
        r[rng.random(r.size) < p] = np.nan
    return r


def body_hits(world, x, y, yaw, circles_x, radius):
    a, b = world[:, :2], world[:, 2:]
    ab = b - a
    for cx in circles_x:
        q = np.array([x + cx * np.cos(yaw), y + cx * np.sin(yaw)])
        t = np.clip(((q - a) * ab).sum(1) / (ab * ab).sum(1), 0.0, 1.0)
        if np.min(np.hypot(*(a + ab * t[:, None] - q).T)) < radius:
            return True
    return False


def route_goal(direction, x, y, yaw, lidar_x, look):
    """가운데 선 위에서 차에 가장 가까운 점부터 look 만큼 앞의 점을 후륜축 기준으로."""
    pts = np.asarray(CENTER if direction == 'east' else CENTER[::-1], dtype=float)
    seg = pts[1:] - pts[:-1]
    lens = np.hypot(seg[:, 0], seg[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    t = np.clip(((np.array([x, y]) - pts[:-1]) * seg).sum(1) / lens ** 2, 0.0, 1.0)
    proj = pts[:-1] + seg * t[:, None]
    k = int(np.argmin(np.hypot(*(proj - [x, y]).T)))
    s_goal = min(cum[k] + t[k] * lens[k] + look, cum[-1])
    j = min(int(np.searchsorted(cum, s_goal, side='right')) - 1, len(seg) - 1)
    gx, gy = pts[j] + seg[j] * (s_goal - cum[j]) / lens[j]
    dx, dy = gx - x, gy - y
    return np.array([np.cos(yaw) * dx + np.sin(yaw) * dy, -np.sin(yaw) * dx + np.cos(yaw) * dy])


def load_gap(path, overrides):
    cfg = yaml.safe_load(open(path, encoding='utf-8'))['gap_follow']['ros__parameters']
    cfg.update(overrides)
    return GapParams(**{k: cfg[k] for k in GapParams.__dataclass_fields__ if k in cfg})


def load_dwa(path):
    cfg = yaml.safe_load(open(path, encoding='utf-8'))['dwa']['ros__parameters']
    cfg = {k: (tuple(v) if isinstance(v, list) else v) for k, v in cfg.items()}
    return DwaParams(**{k: cfg[k] for k in DwaParams.__dataclass_fields__ if k in cfg})


def run(ctrl, direction, offset, dropout, seed, gp, dp, car, max_t=40.0):
    world = build_world()
    rng = np.random.default_rng(seed)
    angles = beam_angles()
    (x, y, yaw), done = STARTS[direction]
    sx, sy = SIDE[direction]
    x, y = x + sx * offset, y + sy * offset
    dt = 0.05
    delay = int(round(car['latency'] / dt))
    queue = [(0.0, 0.0)] * delay        # 지연 중인 (조향, 속도) 명령
    steer_act, cmd_steer = 0.0, 0.0
    left, right = np.radians(car['left_deg']), np.radians(car['right_deg'])
    rate = np.radians(car['rate_deg']) * dt
    path, result, t = [(x, y, yaw)], 'timeout', 0.0
    moved_at, last_pos = 0.0, (x, y)
    v = 0.0
    while t < max_t:
        r = scan_from(world, x, y, yaw, car['lidar_x'], angles, 0.02, dropout, rng)
        if ctrl == 'dwa':
            cmd_steer, cmd_v = follow_dwa(r, angles, dp, prev_steer=cmd_steer, speed=v)
        elif ctrl == 'dwa_route':
            goal = route_goal(direction, x, y, yaw, car['lidar_x'], car['goal_look'])
            cmd_steer, cmd_v = follow_dwa(r, angles, dp, prev_steer=cmd_steer, speed=v, goal=goal)
        else:
            cmd_steer, cmd_v = follow_gap(r, angles, gp)
        queue.append((cmd_steer, cmd_v))
        want, v = queue.pop(0)
        want = float(np.clip(want, -right, left))
        steer_act += float(np.clip(want - steer_act, -rate, rate))
        x += v * np.cos(yaw) * dt
        y += v * np.sin(yaw) * dt
        yaw += v / car['wheelbase'] * np.tan(steer_act) * dt
        t += dt
        path.append((x, y, yaw))
        if body_hits(world, x, y, yaw, car['circles_x'], car['radius']):
            result = 'crash'
            break
        if done(x, y):
            result = 'done'
            break
        if np.hypot(x - last_pos[0], y - last_pos[1]) > 0.1:
            moved_at, last_pos = t, (x, y)
        elif t - moved_at > 3.0:
            result = 'stuck'
            break
    return result, t, np.array(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--params', default=str(ROOT / 'config' / 'params.yaml'))
    ap.add_argument('--dwa', default=str(ROOT / 'config' / 'dwa.yaml'))
    ap.add_argument('--offsets', type=float, nargs='+', default=[-0.15, 0.0, 0.15])
    ap.add_argument('--dropouts', nargs='+', default=['none', 'light', 'duct'])
    ap.add_argument('--seeds', type=int, default=2)
    ap.add_argument('--plot', default='')
    ap.add_argument('--set', nargs='*', default=[], help='dwa 파라미터 덮어쓰기 (예: horizon=2.4 w_goal=4)')
    ap.add_argument('--directions', nargs='+', default=list(STARTS))
    ap.add_argument('--only', nargs='*', default=[], help='이 방법만 (예: dwa dwa+route)')
    ap.add_argument('--goal-look', type=float, default=2.5, help='dwa+route 목표점 거리 (m)')
    ap.add_argument('--right-deg', type=float, default=13.0, help='차의 오른쪽 최대 조향 (서보 상한)')
    args = ap.parse_args()

    car = dict(wheelbase=0.323, lidar_x=0.27, left_deg=20.0, right_deg=args.right_deg, rate_deg=180.0,
               latency=0.25, circles_x=(0.06, 0.17, 0.28), radius=0.144, goal_look=args.goal_look)
    # gap: 팀 safe.yaml 의 지금 값 (half_width 0.3), 속도 상한은 dwa 와 같게 0.7
    ctrls = {
        'gap(angle)': ('gap', load_gap(args.params, dict(half_width=0.3, max_speed=0.7))),
        'gap(pursuit)': ('gap', load_gap(args.params, dict(half_width=0.3, max_speed=0.7, steer_mode='pursuit',
                                                           wheelbase=0.323, lidar_x=0.27))),
        'dwa': ('dwa', None),
        'dwa+route': ('dwa_route', None),
    }
    if args.only:
        ctrls = {k: v for k, v in ctrls.items() if k in args.only}
    dp = load_dwa(args.dwa)
    if args.set:
        import dataclasses
        dp = dataclasses.replace(dp, **{k: type(getattr(dp, k))(v) for k, v in (a.split('=') for a in args.set)})
    rows, keep = [], {}
    for name, (ctrl, gp) in ctrls.items():
        for direction in args.directions:
            for dropout in args.dropouts:
                res = []
                for off in args.offsets:
                    for seed in range(args.seeds):
                        out = run(ctrl, direction, off, dropout, seed, gp, dp, car)
                        res.append(out)
                        keep.setdefault((name, direction), []).append((dropout, off, seed) + out)
                ok = [r for r in res if r[0] == 'done']
                fails = {k: sum(r[0] == k for r in res) for k in ('crash', 'stuck', 'timeout')}
                rows.append((name, direction, dropout, len(ok), len(res),
                             np.mean([r[1] for r in ok]) if ok else float('nan'), fails))
    print(f'오른쪽 최대 조향 {args.right_deg:.0f}°, 지연 {car["latency"]} s, 출발 위치 {args.offsets}, 시드 {args.seeds}개')
    print(f'{"방법":<13}{"방향":<7}{"드롭아웃":<8}{"통과":>6}  {"평균 시간":>8}  실패')
    for name, d, dr, n_ok, n, tm, f in rows:
        fail = ', '.join(f'{k} {v}' for k, v in f.items() if v) or '-'
        print(f'{name:<13}{d:<7}{dr:<8}{n_ok:>3}/{n:<3} {tm:8.1f} s  {fail}')

    if args.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        world = build_world()
        names = list(ctrls)
        fig, axs = plt.subplots(2, len(names), figsize=(5.2 * len(names), 9.5), squeeze=False)
        colors = {'done': 'tab:blue', 'crash': 'tab:red', 'stuck': 'tab:orange', 'timeout': 'tab:gray'}
        for col, name in enumerate(names):
            for row, direction in enumerate(STARTS):
                ax = axs[row, col]
                if (name, direction) not in keep:
                    ax.axis('off')
                    continue
                for s in world:
                    ax.plot(s[[0, 2]], s[[1, 3]], 'k-', lw=2)
                runs = keep[(name, direction)]
                for dropout, off, seed, result, t, path in runs:
                    if dropout != 'duct':
                        continue
                    ax.plot(path[:, 0], path[:, 1], '-', color=colors[result], lw=1, alpha=.8)
                    if result != 'done':
                        ax.plot(*path[-1, :2], 'x', color=colors[result], ms=8)
                n_ok = sum(r[3] == 'done' for r in runs)
                ax.set_title(f'{name} / {direction}: {n_ok}/{len(runs)} (dropout: all)\nlines = duct dropout runs',
                             fontsize=9)
                ax.set_aspect('equal'); ax.set_xlim(-1, 6.2); ax.set_ylim(-3, 3.1); ax.grid(alpha=.3)
        fig.suptitle(f'1201 widened corner + box (blue = through, red x = crash, orange x = stuck), '
                     f'right steer {args.right_deg:.0f}°', fontsize=11)
        fig.tight_layout()
        pathlib.Path(args.plot).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.plot, dpi=100)
        print('그림:', args.plot)


if __name__ == '__main__':
    main()
