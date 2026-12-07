"""전체 코스 시뮬: 덕트(라이다) 구간 + 카메라 차선 구간을 한 바퀴로 잇고, 파이프 변형·무작위 박스에서 방법을 비교한다.

ROS·f1sim 없이 numpy + matplotlib + pyyaml (+ OpenCV 있으면 빠름) 만으로 우분투에서 돈다.

    python3 sim/course_sim.py                                  # 기본: 두 방향 × 시도 10번 × 4가지 방법
    python3 sim/course_sim.py --trials 3 --laps 1 --jobs 2      # 빨리 한 번
    python3 sim/course_sim.py --plot docs/course_sim.png --save docs/course_sim.json

코스 (12/1 bag 5개를 맞춘 지도에서 대략 딴 ㄷ자 덕트 + 오른쪽 카메라 구간, 좌표 m)
- 덕트: 위쪽 직선 6.5 m(폭 1.05) → 왼쪽 위 코너 → 왼쪽 변 8 m(폭 1.2, S자 굽이) → 왼쪽 아래 코너 → 아래쪽 6.5 m(폭 1.2)
- 왼쪽 위 코너 바깥은 1201_2024 처럼 1.3 m 넘게 움푹 넓어져 있다.
- 카메라 구간: 덕트 끝을 오른쪽으로 잇는 차선. 벽이 없다. 모든 방법이 같은 차선 추종으로 달린다.
- ccw: 위쪽을 서쪽으로 → 코너는 왼쪽 꺾임 (1201_2018·2021·2024 방향)
  cw : 아래쪽을 서쪽으로 → 코너는 오른쪽 꺾임, 넓어진 코너를 오른쪽 13° 로 (1201_2023·2025 방향)

시도마다 바뀌는 것
- 파이프 변형: 덕트 벽 꼭짓점을 표준편차 --deform (기본 0.1 m) 로 밀고, 각 변 전체도 같은 크기로 민다
- 박스 --boxes 개 (0.3 m): 덕트 안 무작위. 차가 지나갈 틈(0.45 m)이 한쪽에라도 있는 곳만
- odom 거리 배율 오차 ±10 %, 자이로 바이어스 0.5 °/s, 라이다 드롭아웃과 잡음 2 cm
  (SIM_DROPOUT=duct: 12/1 검은 덕트, 유효 27 % / 1203: 12/3 실측, 유효 약 90 % / none)

차: 축간 0.323 m, 조향 왼쪽 20° / 오른쪽 13°, 변화율 180°/s, 명령 지연 0.25 s, 최고 0.7 m/s (차선 0.6 m/s)

환경변수 (12/3~12/7 추가)
- SIM_TEAM_PARAMS=<팀 repo>: 팀 safe.yaml 의 dwa_planner 값과 실측 차체(원 5개, 라이다 0.265 m)
- SIM_LEFT_DEG / SIM_RIGHT_DEG: 차의 조향 한계. SIM_SET="이름=값 ...": DWA·코스 기억 파라미터 덮어쓰기
- SIM_DROPOUT=duct|1203|none, SIM_RECOVER=1: DWA 가 막혀 서면 짧게 후진
- SIM_PHYS=1: 가감속 한계(3.0 / 4.0 m/s²)와 옆 가속도 한계 SIM_MU(기본 4.0 m/s², 넘으면 덜 돈다). 고속 비교는 꼭 켠다
- SIM_FAST=1: config/dwa_fast.yaml (fast 브랜치의 고속 DWA 값)

방법 (덕트 구간에서만 다르다)
- team       : 팀 레포 repackage 스택 그대로 (plan_walls/plan_gap + tracking + ModeManager AEB, RECOVER 끔). --team-repo
- wall+gap   : 이 레포의 follow_walls, 장애물이 보이면 follow_gap (팀 mode_manager 와 같은 장애물 판정)
- dwa        : DWA 만 (goal 없음)
- dwa+memory : DWA + 코스 기억 (odom·자이로·벽으로 위치 추정, 덕트 입구에서 다시 맞춤)
- dwa+truth  : DWA + 참 위치로 만든 goal (코스 기억이 완벽할 때의 상한)
실패: 충돌, 또는 4 s 동안 0.1 m 도 못 감 (실차라면 사람이 개입). AEB·후진은 넣지 않았다.
"""
import argparse
import json
import multiprocessing as mp
import os
import pathlib
import sys
import time

import numpy as np
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
M = {}  # 불러온 함수들. 팀 스택과 이 레포는 패키지 이름(perception, control)이 같아서 프로세스를 나눠 불러온다


def setup(kind, team_repo=''):
    """kind 'mine': 이 레포 core. 'team': 팀 레포(repackage 브랜치) core. 워커 프로세스마다 한 번."""
    if kind == 'team':
        team = pathlib.Path(team_repo).expanduser()
        sys.path[:0] = [str(team / 'src' / p) for p in ('perception', 'local_planner', 'control', 'mode_manager')]
        from perception.core.synth import beam_angles, raycast
        M.update(beam_angles=beam_angles, raycast=raycast, team=team)
        return
    sys.path[:0] = [str(ROOT / 'src' / 'perception'), str(ROOT / 'src' / 'control')]
    from control.core import course as C
    from control.core.dwa import DwaParams, follow_dwa
    from control.core.gap import GapParams, follow_gap
    from control.core.wall import PID, WallParams, follow_walls
    from perception.core.scan_utils import cluster_scan, find_obstacles
    from perception.core.synth import beam_angles, raycast
    M.update(C=C, DwaParams=DwaParams, follow_dwa=follow_dwa, GapParams=GapParams, follow_gap=follow_gap,
             PID=PID, WallParams=WallParams, follow_walls=follow_walls, cluster_scan=cluster_scan,
             find_obstacles=find_obstacles, beam_angles=beam_angles, raycast=raycast)


def raycast(angles, segments, max_range=25.0):
    return M['raycast'](angles, segments, max_range=max_range)


# ---------------------------------------------------------------- 코스 (ccw 순서)
DUCT_CENTER = [(6.5, 0.0), (0.0, 0.0), (0.0, -2.5), (0.35, -3.5), (-0.1, -4.5), (0.0, -5.5),
               (0.0, -8.0), (6.5, -8.0)]
LANE_CENTER = [(6.5, -8.0), (7.5, -8.0), (8.5, -7.0), (8.5, -1.0), (7.5, 0.0), (6.5, 0.0)]
INNER = [(6.5, -0.525), (0.6, -0.525), (0.6, -2.5), (0.95, -3.5), (0.5, -4.5), (0.6, -5.5),
         (0.6, -7.4), (6.5, -7.4)]
OUTER = [(6.5, 0.525), (2.4, 0.525), (1.8, 1.3), (1.0, 1.9), (0.0, 1.85), (-0.6, 1.0),
         (-0.6, -2.5), (-0.25, -3.5), (-0.7, -4.5), (-0.6, -5.5), (-0.6, -8.6), (6.5, -8.6)]
ROOM = [(-3.0, -11.0), (11.5, -11.0), (11.5, 4.0), (-3.0, 4.0), (-3.0, -11.0)]  # 방 벽 (먼 곳)
WALL_SIDES = {'top': (0, 1, 0, 6), 'left': (2, 6, 6, 10), 'bottom': (6, 7, 10, 11)}  # 변별 꼭짓점 (inner, outer)
# 코스 기억에 넣는 값: 사람이 줄자로 잰 정도의 대략값. S자 굽이는 일부러 안 넣었다.
LEGS = {'ccw': [[6.5, 90, 1.05], [8.0, 90, 1.2], [6.5, 0, 1.2]],
        'cw': [[6.5, -90, 1.2], [8.0, -90, 1.2], [6.5, 0, 1.05]]}

CAR = dict(wheelbase=0.323, lidar_x=0.27, left_deg=float(os.environ.get('SIM_LEFT_DEG', 20.0)), right_deg=float(os.environ.get('SIM_RIGHT_DEG', 13.0)), rate_deg=180.0, latency=0.25,
           circles_x=(0.06, 0.17, 0.28), radius=0.144, v_lane=0.6)
if os.environ.get('SIM_TEAM_PARAMS'):   # 12/3 팀 레포: 차체를 실측(앞뒤 범퍼까지)으로, 라이다 0.265 m
    CAR.update(lidar_x=0.265, circles_x=(-0.057, 0.046, 0.15, 0.254, 0.357), radius=0.145)
METHODS = ['team', 'wall+gap', 'dwa', 'dwa+memory', 'dwa+truth']


def polyline(pts):
    pts = np.asarray(pts, dtype=float)
    return np.hstack([pts[:-1], pts[1:]])


def loop_center(direction):
    pts = DUCT_CENTER + LANE_CENTER[1:]
    return np.asarray(pts if direction == 'ccw' else pts[::-1], dtype=float)


def project(path, x, y):
    """닫힌 경로 위 가장 가까운 점의 누적 길이 s."""
    seg = path[1:] - path[:-1]
    lens = np.hypot(*seg.T)
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    t = np.clip(((np.array([x, y]) - path[:-1]) * seg).sum(1) / lens ** 2, 0.0, 1.0)
    proj = path[:-1] + seg * t[:, None]
    k = int(np.argmin(np.hypot(*(proj - [x, y]).T)))
    return cum[k] + t[k] * lens[k], cum[-1]


def point_at(path, s):
    seg = path[1:] - path[:-1]
    lens = np.hypot(*seg.T)
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    s = s % cum[-1]
    j = min(int(np.searchsorted(cum, s, side='right')) - 1, len(seg) - 1)
    return path[j] + seg[j] * (s - cum[j]) / lens[j]


def in_duct(x, y):
    return x < 6.5 and -8.9 < y < 2.2


# ---------------------------------------------------------------- 시도마다 바뀌는 세계
def make_world(rng, deform, n_boxes):
    inner, outer = np.array(INNER, float), np.array(OUTER, float)
    for _ in range(50):
        di, do = inner.copy(), outer.copy()
        if deform > 0:
            di[1:-1] += np.clip(rng.normal(0, deform, di[1:-1].shape), -2.5 * deform, 2.5 * deform)
            do[1:-1] += np.clip(rng.normal(0, deform, do[1:-1].shape), -2.5 * deform, 2.5 * deform)
            for i0, i1, o0, o1 in WALL_SIDES.values():   # 변 전체가 같이 밀린다
                shift = np.clip(rng.normal(0, deform, 2), -2 * deform, 2 * deform)
                di[max(i0, 1):min(i1 + 1, len(di) - 1)] += shift
                do[max(o0, 1):min(o1 + 1, len(do) - 1)] += shift
        if min_gap(di, do) >= 0.85:
            break
    boxes = []
    center = np.asarray(DUCT_CENTER, float)
    tries = 0
    while len(boxes) < n_boxes and tries < 500:
        tries += 1
        s_tot = project(center, *center[-1])[1]
        s = rng.uniform(1.0, s_tot - 1.0)
        c = point_at(center, s)
        seg = center[1:] - center[:-1]
        j = min(int(np.searchsorted(np.cumsum(np.hypot(*seg.T)), s)), len(seg) - 1)
        tvec = seg[j] / np.hypot(*seg[j])
        nvec = np.array([-tvec[1], tvec[0]])
        b = c + nvec * rng.uniform(-0.3, 0.3)
        if any(np.hypot(*(b - q[:2])) < 1.5 for q in boxes):
            continue
        # 한쪽에라도 0.45 m 틈: 박스 중심에서 좌우로 벽까지 거리
        walls = np.vstack([polyline(di), polyline(do)])
        gaps = [ray_free(walls, b, side * nvec) - 0.15 for side in (1, -1)]
        if max(gaps) >= 0.45:
            boxes.append((b[0], b[1], np.arctan2(tvec[1], tvec[0])))
    segs = [polyline(di), polyline(do), polyline(ROOM)]
    for bx, by, th in boxes:
        h = 0.15
        corners = np.array([[-h, -h], [h, -h], [h, h], [-h, h], [-h, -h]])
        c, s = np.cos(th), np.sin(th)
        segs.append(polyline(corners @ np.array([[c, s], [-s, c]]) + [bx, by]))
    return np.vstack(segs), di, do, boxes


def ray_free(walls, origin, direction, max_r=3.0):
    a = np.arctan2(direction[1], direction[0])
    local = walls - np.array([origin[0], origin[1], origin[0], origin[1]])
    r = raycast(np.array([a]), local, max_range=max_r)[0]
    return max_r if np.isnan(r) else r


def min_gap(inner, outer):
    pts = np.vstack([np.linspace(inner[i], inner[i + 1], 20) for i in range(len(inner) - 1)])
    segs = polyline(outer)
    a, b = segs[:, :2], segs[:, 2:]
    ab = b - a
    d = []
    for q in pts:
        t = np.clip(((q - a) * ab).sum(1) / (ab * ab).sum(1), 0, 1)
        d.append(np.min(np.hypot(*(a + ab * t[:, None] - q).T)))
    return min(d)


# ---------------------------------------------------------------- 센서와 차
def scan_from(world, x, y, yaw, angles, rng):
    lx, ly = x + CAR['lidar_x'] * np.cos(yaw), y + CAR['lidar_x'] * np.sin(yaw)
    c, s = np.cos(-yaw), np.sin(-yaw)
    px, py = world[:, [0, 2]] - lx, world[:, [1, 3]] - ly
    local = np.stack([c * px[:, 0] - s * py[:, 0], s * px[:, 0] + c * py[:, 0],
                      c * px[:, 1] - s * py[:, 1], s * px[:, 1] + c * py[:, 1]], axis=1)
    r = raycast(angles, local, max_range=12.0)
    r = r + rng.normal(0.0, 0.02, r.size)
    mode = os.environ.get('SIM_DROPOUT', 'duct')
    if mode == 'duct':
        p = 0.25 + 0.70 * np.clip((np.nan_to_num(r, nan=9.0) - 0.8) / 0.6, 0.0, 1.0)  # 검은 덕트 (12/1, 유효 27 %)
        r[rng.random(r.size) < p] = np.nan
    elif mode == '1203':   # 12/3 bag: 덕트 안 ±120° 유효 88~92 %, 거리와 거의 무관
        r[rng.random(r.size) < 0.1] = np.nan
    return r


def body_hits(world, x, y, yaw):
    a, b = world[:, :2], world[:, 2:]
    ab = b - a
    for cx in CAR['circles_x']:
        q = np.array([x + cx * np.cos(yaw), y + cx * np.sin(yaw)])
        t = np.clip(((q - a) * ab).sum(1) / (ab * ab).sum(1), 0.0, 1.0)
        if np.min(np.hypot(*(a + ab * t[:, None] - q).T)) < CAR['radius']:
            return True
    return False


def lane_steer(path, x, y, yaw, rng, look=0.8):
    s, _ = project(path, x, y)
    g = point_at(path, s + look) + rng.normal(0, 0.02, 2)   # 카메라 waypoint 잡음
    dx, dy = g - [x, y]
    gx, gy = np.cos(yaw) * dx + np.sin(yaw) * dy, -np.sin(yaw) * dx + np.cos(yaw) * dy
    return float(np.arctan(CAR['wheelbase'] * 2 * gy / (gx * gx + gy * gy)))


# ---------------------------------------------------------------- 파라미터
def load_params():
    C = M['C']
    cfg = yaml.safe_load(open(ROOT / 'config' / 'params.yaml', encoding='utf-8'))
    g = dict(cfg['gap_follow']['ros__parameters'], half_width=0.3, max_speed=0.7, steer_mode='pursuit',
             wheelbase=0.323, lidar_x=0.27)
    w = dict(cfg['wall_follow']['ros__parameters'], speeds=[0.7, 0.6, 0.4])
    gp = M['GapParams'](**{k: g[k] for k in M['GapParams'].__dataclass_fields__ if k in g})
    wp = M['WallParams'](**{k: w[k] for k in M['WallParams'].__dataclass_fields__ if k in w})
    d = yaml.safe_load(open(ROOT / 'config' / 'dwa.yaml', encoding='utf-8'))['dwa']['ros__parameters']
    dp = M['DwaParams'](**{k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items()
                           if k in M['DwaParams'].__dataclass_fields__})
    c = yaml.safe_load(open(ROOT / 'config' / 'course.yaml', encoding='utf-8'))['course']['ros__parameters']
    team = os.environ.get('SIM_TEAM_PARAMS', '')
    if team:   # 팀 레포 safe.yaml 의 dwa_planner 값을 그대로 쓴다 (실차에 올라가는 값). 속도 관련만 이 레포 값
        t = yaml.safe_load((pathlib.Path(team).expanduser() / 'src/bringup/config/safe.yaml').read_text())
        t = t['dwa_planner']['ros__parameters']
        d = dict(d, **{k: v for k, v in t.items() if k in M['DwaParams'].__dataclass_fields__})
        c = dict(c, **{k: v for k, v in t.items() if k in C.CourseParams.__dataclass_fields__})
        dp = M['DwaParams'](**{k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items()
                               if k in M['DwaParams'].__dataclass_fields__})
    cp = C.CourseParams(**{k: v for k, v in c.items() if k in C.CourseParams.__dataclass_fields__})
    import dataclasses
    if os.environ.get('SIM_FAST', '') == '1':   # config/dwa_fast.yaml 을 덮어쓴다 (fast 브랜치)
        f = yaml.safe_load(open(ROOT / 'config' / 'dwa_fast.yaml', encoding='utf-8'))['dwa']['ros__parameters']
        dp = dataclasses.replace(dp, **{k: v for k, v in f.items() if k in dp.__dataclass_fields__})
    # 실험용 덮어쓰기: 환경변수 SIM_SET="horizon=2.4 look=3.0" (dwa 와 course 파라미터 이름으로)
    for kv in os.environ.get('SIM_SET', '').split():
        k, v = kv.split('=')
        if k in dp.__dataclass_fields__:
            dp = dataclasses.replace(dp, **{k: type(getattr(dp, k))(v)})
        elif k in cp.__dataclass_fields__:
            cp = dataclasses.replace(cp, **{k: type(getattr(cp, k))(v)})
    return gp, wp, dp, cp


class TeamStack:
    """팀 레포 repackage 의 core 를 tools/sim_check/run.py 의 Stack 과 같은 순서로 부른다 (AUTO, RECOVER 꺼짐).

    값은 팀 safe.yaml 그대로 (속도 상한도 팀 값). 덕트에 들어올 때마다 새로 만든다 (LANE 은 이 시뮬이 따로 몬다).
    """

    def __init__(self, team):
        from dataclasses import fields
        from control.core.tracking import PID, TrackParams, track
        from local_planner.core.gap import GapParams, plan_gap
        from local_planner.core.wall import WallParams, plan_walls
        from mode_manager.core.fsm import Mode
        from mode_manager.core.manager import ManagerParams, ModeManager
        from perception.core.scan_utils import ScanFilterParams, crop_fov
        cfg = yaml.safe_load((team / 'src' / 'bringup' / 'config' / 'safe.yaml').read_text())

        def load(node, cls, **over):
            v = dict(cfg[node]['ros__parameters'], **over)
            return cls(**{f.name: v[f.name] for f in fields(cls)})
        self.f = load('scan_filter', ScanFilterParams)
        self.wall_p, self.gap_p = load('wall_planner', WallParams), load('gap_planner', GapParams)
        self.wall_t, self.gap_t = load('wall_follow', TrackParams), load('gap_follow', TrackParams)
        self.m = ModeManager(load('mode_manager', ManagerParams, force_mode='AUTO', initial_mode='WALL',
                                  recover_enable=False))
        self.Mode, self.track, self.crop_fov = Mode, track, crop_fov
        self.plan_walls, self.plan_gap = plan_walls, plan_gap
        self.pids = {Mode.WALL: PID(self.wall_t.kp, self.wall_t.ki, self.wall_t.kd, self.wall_t.i_limit),
                     Mode.GAP: PID(self.gap_t.kp, self.gap_t.ki, self.gap_t.kd, self.gap_t.i_limit)}
        self.last_t = None

    def step(self, ranges, angles, speed, t):
        ranges, angles = self.crop_fov(ranges, angles, self.f.fov_deg)
        dt = 0.0 if self.last_t is None else t - self.last_t
        self.last_t = t
        self.m.on_odom(speed, t)
        self.m.on_scan(ranges, angles, t)
        for mode, plan, tp in ((self.Mode.WALL, self.plan_walls(ranges, angles, self.wall_p), self.wall_t),
                               (self.Mode.GAP, self.plan_gap(ranges, angles, self.gap_p), self.gap_t)):
            steer, cmd = self.track(*plan, self.pids[mode], dt, tp)
            self.m.on_command(mode, steer, cmd, t)
        out = self.m.output(t)
        return out.steer, out.speed


PHYS = dict(on=os.environ.get('SIM_PHYS', '') == '1', a_acc=3.0, a_dec=4.0, mu=float(os.environ.get('SIM_MU', 4.0)))
# a_acc: 팀 fast.yaml max_accel 3.0. a_dec: 12/3 bag 에서 본 감속 2.9 m/s² 보다 조금 크게.
# mu: 옆 가속도 한계 (m/s²). 12/3 2111 에서 2.9 m/s² 까지 덜 돌지 않았다 (1.48 m/s, 14.5° 가 실제 14.7°). 진짜 한계는 모른다.


def next_corner(state, course, cp):
    """코스 기억 상태에서 다음 큰 코너(snap_turn_deg 이상)까지 거리. 없으면 None."""
    if state is None or not state.active:
        return None
    big = np.abs(np.degrees(course.turns)) >= cp.snap_turn_deg
    ahead = [j for j in range(max(state.k, 0), len(course.turns)) if big[j] and course.s_at[j] > state.s - 0.3]
    return float(course.s_at[ahead[0]] - state.s) if ahead else None


REC = dict(on=os.environ.get('SIM_RECOVER', '') == '1', after_s=1.0, speed=0.5, dist=0.4, max_s=1.5, tries=3,
           reset_s=3.0, side_deg=90.0, rear_x=0.8, rear_half=0.25)


def recover_step(rec, r, angles, steer, v_cmd, v, t, dt):
    """DWA 무효(속도 0)가 after_s 넘게 이어지면 dist 만큼 후진. 조향은 앞쪽 빈 쪽의 반대 (머리가 빈 쪽으로 돈다)."""
    q = REC
    if rec['active']:
        rec['moved'] += abs(v) * dt
        x, y = r * np.cos(angles), r * np.sin(angles)
        rear = np.any(np.isfinite(r) & (x < 0) & (x >= -q['rear_x']) & (np.abs(y) <= q['rear_half']))
        if rec['moved'] >= q['dist'] or t - rec['start'] >= q['max_s'] or rear:
            rec['active'], rec['since'] = False, t
            return 0.0, 0.0
        return rec['steer'], -q['speed']
    if v_cmd > 0:
        rec['since'] = None
        rec['ok_since'] = rec['ok_since'] or t
        if t - rec['ok_since'] >= q['reset_s']:
            rec['tries'] = 0
        return steer, v_cmd
    rec['ok_since'] = None
    rec['since'] = rec['since'] if rec['since'] is not None else t
    if rec['tries'] < q['tries'] and t - rec['since'] >= q['after_s']:
        lim = np.radians(q['side_deg'])
        ok = np.isfinite(r)
        left = np.median(r[ok & (angles > 0) & (angles <= lim)]) if np.any(ok & (angles > 0) & (angles <= lim)) else np.inf
        right = np.median(r[ok & (angles < 0) & (angles >= -lim)]) if np.any(ok & (angles < 0) & (angles >= -lim)) else np.inf
        side = 1.0 if left >= right else -1.0
        rec.update(active=True, moved=0.0, start=t, tries=rec['tries'] + 1,
                   steer=-side * np.radians(min(CAR['left_deg'], CAR['right_deg'])))
        return rec['steer'], -q['speed']
    return steer, 0.0


OBS = dict(break_dist=0.1, break_ratio=0.05, corridor_width=0.6, d_obs=2.0, max_obstacle_len=0.8)  # 팀 safe.yaml


# ---------------------------------------------------------------- 한 번 달리기
def run(method, direction, trial, laps, deform, n_boxes, keep_path=False, corner_fix=True):
    team = method == 'team'
    if not team:
        gp, wp, dp, cp = load_params()
        C = M['C']
    rng = np.random.default_rng(1000 + trial)
    world, di, do, boxes = make_world(rng, deform, n_boxes)
    angles = M['beam_angles']()
    path = loop_center(direction)
    course = None if team else C.course_from_legs(LEGS[direction])
    odo_scale = 1.0 + rng.uniform(-0.1, 0.1)
    gyro_bias = np.radians(rng.normal(0, 0.5))
    # 출발: 카메라 구간 가운데, 덕트 입구까지 약 4 m 전
    s_entry, total = project(path, *(DUCT_CENTER[0] if direction == 'ccw' else DUCT_CENTER[-1]))
    x, y = point_at(path, s_entry - 4.0)
    nx, ny = point_at(path, s_entry - 3.9)
    yaw = float(np.arctan2(ny - y, nx - x))
    s_prev, _ = project(path, x, y)
    progress = 0.0
    dt = 0.05
    queue = [(0.0, 0.0)] * int(round(CAR['latency'] / dt))
    steer_act, cmd_steer, v = 0.0, 0.0, 0.0
    left, right = np.radians(CAR['left_deg']), np.radians(CAR['right_deg'])
    rate = np.radians(CAR['rate_deg']) * dt
    pid = None if team else M['PID'](wp.kp, wp.ki, wp.kd, wp.i_limit)
    mem = None if team else C.CourseState()
    stack = None
    was_duct = False
    trace, result, t = [], 'timeout', 0.0
    moved_at, last_pos = 0.0, (x, y)
    goal = None
    rec = dict(since=None, active=False, moved=0.0, start=0.0, tries=0, ok_since=None, steer=0.0)
    max_t = laps * total / 0.35 + 20.0
    while t < max_t:
        duct = in_duct(x, y)
        r = scan_from(world, x, y, yaw, angles, rng)
        if duct and not was_duct:             # 덕트 입구: 코스 기억을 다시 맞춘다
            if team:
                stack = TeamStack(M['team'])
            else:
                pose = C.corridor_pose(r, angles, CAR['lidar_x'])
                mem = C.course_reset(course, *((pose[0], pose[2]) if pose else (0.0, 0.0)), scale=mem.scale)
        was_duct = duct
        if not duct:
            cmd_steer, cmd_v = lane_steer(path, x, y, yaw, rng), CAR['v_lane']
            goal = None
        elif team:
            cmd_steer, cmd_v = stack.step(r, angles, v, t)
        elif method == 'wall+gap':
            clusters = M['cluster_scan'](r, angles, OBS['break_dist'], OBS['break_ratio'])
            obs = M['find_obstacles'](clusters, OBS['corridor_width'], OBS['d_obs'], OBS['max_obstacle_len'])
            if obs:
                cmd_steer, cmd_v = M['follow_gap'](r, angles, gp)
            else:
                cmd_steer, cmd_v = M['follow_walls'](r, angles, pid, dt, wp)
        else:
            if method == 'dwa+memory':
                goal = C.course_goal(mem, course, cp)
            elif method == 'dwa+truth':  # 같은 goal 계산에 참 위치를 넣는다 (코스 기억이 완벽할 때)
                ex, ey = DUCT_CENTER[0] if direction == 'ccw' else DUCT_CENTER[-1]
                cx, cy = -(x - ex), -(y - ey)          # 코스 좌표: 입구 원점, 첫 구간(서쪽)이 +x
                goal = C.course_goal(C.course_state_from_pose(course, cx, cy, yaw - np.pi), course, cp)
            else:
                goal = None
            corner = None
            if goal is not None and method == 'dwa+memory':
                corner = next_corner(mem, course, cp)
            elif goal is not None:
                corner = next_corner(C.course_state_from_pose(course, cx, cy, yaw - np.pi), course, cp)
            kw = dict(corner_dist=corner) if 'corner_dist' in M['follow_dwa'].__code__.co_varnames else {}
            cmd_steer, cmd_v = M['follow_dwa'](r, angles, dp, prev_steer=cmd_steer, speed=v, goal=goal, **kw)
            if REC['on']:   # DWA 가 막혀 섰을 때 짧게 후진 (팀 mode_manager RECOVER 와 같은 꼴, 트리거만 DWA 무효)
                cmd_steer, cmd_v = recover_step(rec, r, angles, cmd_steer, cmd_v, v, t, dt)
        queue.append((cmd_steer, cmd_v))
        want, v_cmd = queue.pop(0)
        want = float(np.clip(want, -right, left))
        steer_act += float(np.clip(want - steer_act, -rate, rate))
        if PHYS['on']:   # 가감속 한계, 옆 가속도가 mu 를 넘으면 미끄러져 덜 돈다 (언더스티어)
            v += float(np.clip(v_cmd - v, -PHYS['a_dec'] * dt, PHYS['a_acc'] * dt))
            kappa = np.tan(steer_act) / CAR['wheelbase']
            if v > 0.1 and abs(kappa) * v * v > PHYS['mu']:
                kappa = np.sign(kappa) * PHYS['mu'] / (v * v)
            dyaw = v * kappa * dt
        else:
            v = v_cmd
            dyaw = v / CAR['wheelbase'] * np.tan(steer_act) * dt
        x += v * np.cos(yaw + dyaw / 2) * dt
        y += v * np.sin(yaw + dyaw / 2) * dt
        yaw += dyaw
        t += dt
        # 코스 기억: odom(배율 오차) + 자이로(바이어스·잡음) + 벽
        if mem is not None and mem.active:
            wall = C.corridor_pose(r, angles, CAR['lidar_x'])
            mem = C.course_step(mem, course, v * dt * odo_scale,
                              dyaw + (gyro_bias + rng.normal(0, np.radians(1.0))) * dt, wall, cp)
            if corner_fix:  # 코너 앞에서 안쪽 벽이 끊기는 곳으로 거리를 고친다
                mem = C.course_corner_fix(mem, course, r, angles, CAR['lidar_x'], p=cp)
        s_now, _ = project(path, x, y)
        step = (s_now - s_prev + total / 2) % total - total / 2
        progress += step
        s_prev = s_now
        if keep_path:
            est = true = (np.nan, np.nan, np.nan)
            if course is not None and duct:
                ex, ey = DUCT_CENTER[0] if direction == 'ccw' else DUCT_CENTER[-1]
                ts = C.course_state_from_pose(course, -(x - ex), -(y - ey), yaw - np.pi)
                true = (ts.s, ts.d, ts.psi)
                if mem is not None and mem.active:
                    est = (mem.s, mem.d, mem.psi)
            trace.append((x, y, duct, goal is not None) + tuple(est) + tuple(true) + (v, steer_act, cmd_v, t))
        if body_hits(world, x, y, yaw):
            result = 'crash'
            break
        if progress >= laps * total:
            result = 'done'
            break
        if np.hypot(x - last_pos[0], y - last_pos[1]) > 0.1:
            moved_at, last_pos = t, (x, y)
        elif t - moved_at > 4.0:
            result = 'stuck'
            break
    out = dict(method=method, direction=direction, trial=trial, result=result, t=round(t, 1),
               laps=round(progress / total, 2), x=round(x, 2), y=round(y, 2))
    if keep_path:
        out['path'] = trace
        out['world'] = world.tolist()
        out['boxes'] = boxes
    return out


def _job(a):
    return run(*a)


def run_all(jobs, n_jobs, team_repo):
    """이 레포 방법과 팀 스택을 서로 다른 프로세스 묶음에서 돌린다."""
    ctx = mp.get_context('spawn')
    mine = [j for j in jobs if j[0] != 'team']
    team = [j for j in jobs if j[0] == 'team']
    out = []
    if mine:
        with ctx.Pool(n_jobs, initializer=setup, initargs=('mine',)) as pool:
            out += pool.map(_job, mine)
    if team:
        with ctx.Pool(n_jobs, initializer=setup, initargs=('team', team_repo)) as pool:
            out += pool.map(_job, team)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--trials', type=int, default=10)
    ap.add_argument('--laps', type=int, default=2)
    ap.add_argument('--deform', type=float, default=0.1, help='파이프 변형 표준편차 (m)')
    ap.add_argument('--boxes', type=int, default=2)
    ap.add_argument('--directions', nargs='+', default=['ccw', 'cw'])
    ap.add_argument('--methods', nargs='+', default=METHODS)
    ap.add_argument('--jobs', type=int, default=max(1, mp.cpu_count()))
    ap.add_argument('--plot', default='')
    ap.add_argument('--plot-trial', type=int, default=0)
    ap.add_argument('--save', default='')
    ap.add_argument('--no-corner-fix', action='store_true', help='코스 기억의 코너 앞 거리 보정을 끈다')
    ap.add_argument('--no-dropout', action='store_true', help='검은 덕트 빔 손실을 끈다 (팀 f1sim 처럼)')
    ap.add_argument('--team-repo', default='~/2026AUTOLAB_team2',
                    help='팀 레포 경로 (repackage 브랜치를 체크아웃해 둔 것). 없으면 team 방법을 뺀다')
    args = ap.parse_args()
    if args.no_dropout:
        os.environ['SIM_DROPOUT'] = 'none'   # spawn 워커가 물려받는다
    team_ok = (pathlib.Path(args.team_repo).expanduser() / 'src' / 'local_planner').is_dir()
    if 'team' in args.methods and not team_ok:
        print(f'팀 레포(repackage)가 {args.team_repo} 에 없어서 team 방법은 뺀다 (--team-repo 로 경로 지정)')
        args.methods = [m for m in args.methods if m != 'team']

    jobs = [(m, d, k, args.laps, args.deform, args.boxes, False, not args.no_corner_fix) for d in args.directions
            for m in args.methods for k in range(args.trials)]
    t0 = time.time()
    res = run_all(jobs, args.jobs, args.team_repo)
    print(f'{len(res)}번, {time.time() - t0:.0f} s. 변형 σ {args.deform} m, 박스 {args.boxes}개, {args.laps}바퀴, '
          f'오른쪽 조향 {CAR["right_deg"]:.0f}°\n')
    print(f'{"방향":<5}{"방법":<12}{"완주":>7}  {"평균 랩":>7}  실패 (충돌/멈춤/시간초과)')
    table = []
    for d in args.directions:
        for m in args.methods:
            rs = [r for r in res if r['method'] == m and r['direction'] == d]
            ok = [r for r in rs if r['result'] == 'done']
            f = [sum(r['result'] == k for r in rs) for k in ('crash', 'stuck', 'timeout')]
            lap = np.mean([r['t'] / args.laps for r in ok]) if ok else float('nan')
            table.append(dict(direction=d, method=m, done=len(ok), n=len(rs), lap=lap, fails=f))
            print(f'{d:<5}{m:<12}{len(ok):>3}/{len(rs):<3}  {lap:6.1f} s  {f[0]}/{f[1]}/{f[2]}')
    if args.save:
        json.dump(dict(args=vars(args), table=table, runs=res), open(args.save, 'w'), ensure_ascii=False, indent=1)
        print('저장:', args.save)
    if args.plot:
        plot(args)


def plot(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    k = args.plot_trial
    fig, axs = plt.subplots(len(args.directions), len(args.methods),
                            figsize=(4.4 * len(args.methods), 5.0 * len(args.directions)), squeeze=False)
    colors = {'done': 'tab:blue', 'crash': 'tab:red', 'stuck': 'tab:orange', 'timeout': 'tab:gray'}
    runs = run_all([(m, d, k, args.laps, args.deform, args.boxes, True, not args.no_corner_fix)
                    for d in args.directions for m in args.methods], args.jobs, args.team_repo)
    for row, d in enumerate(args.directions):
        for col, m in enumerate(args.methods):
            r = next(q for q in runs if q['method'] == m and q['direction'] == d)
            ax = axs[row, col]
            for s in np.array(r['world']):
                if s[0] < -2.9 or s[0] > 11.4 or s[1] < -10.9 or s[1] > 3.9:
                    continue
                ax.plot(s[[0, 2]], s[[1, 3]], 'k-', lw=1.5)
            lane = np.array(LANE_CENTER)
            ax.plot(lane[:, 0], lane[:, 1], '--', color='gold', lw=2)
            p = np.array([(q[0], q[1]) for q in r['path']])
            ax.plot(p[:, 0], p[:, 1], '-', color=colors[r['result']], lw=1)
            if r['result'] != 'done':
                ax.plot(r['x'], r['y'], 'x', color=colors[r['result']], ms=10, mew=2)
            ax.set_title(f'{d} / {m}: {r["result"]} ({r["laps"]} laps)', fontsize=9)
            ax.set_aspect('equal'); ax.set_xlim(-1.5, 9.5); ax.set_ylim(-9.5, 2.5); ax.grid(alpha=.3)
            ax.tick_params(labelsize=7)
    fig.suptitle(f'course sim, trial {k}: pipes deformed σ={args.deform} m, {args.boxes} boxes, '
                 f'steer L{CAR["left_deg"]:.0f}° R{CAR["right_deg"]:.0f}°, yellow dashed = camera lane section', fontsize=10)
    fig.tight_layout()
    pathlib.Path(args.plot).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.plot, dpi=90)
    print('그림:', args.plot)


if __name__ == '__main__':
    main()
