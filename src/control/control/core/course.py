"""코스 기억: 덕트 구간이 "몇 m 가서 몇 도 꺾이는지"만 기억하고, 지금 그 위 어디쯤인지 추정해 DWA 에 goal 을 준다.

정밀 지도를 쓰지 않는 이유: 학교에서 사람이 오가며 파이프가 조금씩 밀린다. 좌표를 외우면 틀어지지만
"직선 6.5 m → 왼쪽 90° → 직선 8 m → 왼쪽 90°" 같은 순서와 대략의 길이는 그대로다.

추정 방법 (매 스캔)
1. odom 이동 거리 ds 와 자이로 회전 dyaw 로 코스 위 위치를 민다.
   s   : 코스 가운데 선을 따라 간 거리 (m)
   d   : 가운데 선에서 왼쪽으로 벗어난 거리 (m)
   psi : 가운데 선 방향에 대한 차의 방향 (rad, 왼쪽 +)
2. 코너 꼭짓점을 지날 때 그 꼭짓점의 꺾임만큼 psi 를 뺀다. 단 큰 코너(snap_turn_deg 이상)는
   **자이로가 실제로 꺾였다고 할 때만** 넘어간다. odom 거리가 틀려도 코너에서 위치가 다시 맞는다.
   자이로는 벽 보정을 섞지 않은 누적값(yaw_acc)으로 본다. 코너 안에서는 다음 통로 벽이 보여 벽 보정이
   방향을 0 쪽으로 당기기 때문이다 (시뮬에서 이것 때문에 코너를 늦게 알아챘다).
   - 차가 먼저 꺾였다 (s 가 덜 왔다): yaw_acc 가 꺾임의 snap_ratio 를 넘으면 s 를 꼭짓점으로 당긴다.
   - s 가 먼저 왔다 (안 꺾었는데 거리만 찼다): 꼭짓점 뒤 snap_hold 에서 멈춰 기다린다.
3. 좌우 벽이 다 보이면 벽에 직선을 맞춰 잰 옆 위치·방향으로 d, psi 를 조금씩 고친다 (corridor_pose).
   통로 폭이 기억과 다르거나(박스, 움푹한 곳) 방향 차이가 크면(코너) 안 고친다.
3-1. 큰 코너 앞 fix_window 안에서는 꺾을 쪽 안쪽 벽이 끊기는 곳을 보고 s 를 고친다 (course_corner_fix).
   odom 배율 오차 ±10 % 는 코너 앞에서 0.5~0.8 m 가 된다. 오른쪽 13° 로는 그만큼 틀리면 못 꺾는다.
4. 덕트에 들어오는 순간(카메라 구간 → 덕트, 팀 FSM 의 LANE → WALL)에 reset 으로 처음부터 다시 맞춘다.
   그래서 오차가 다음 바퀴로 쌓이지 않는다.

goal: 코스 가운데 선에서 지금 위치보다 look 만큼 앞의 점을 차 기준 (x, y) 로. DWA 의 select(goal=...) 에 넣는다.
덕트 구간 밖(s 가 끝을 넘음)이거나 reset 전이면 None.

rclpy 를 import 하지 않는다. numpy 만 쓴다.
"""
import dataclasses
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CourseParams:
    """코스 기억 파라미터. 값은 config/course.yaml."""

    look: float = 2.5             # m, goal 을 둘 앞쪽 거리
    snap_turn_deg: float = 45.0   # 이보다 큰 꼭짓점만 "자이로로 확인하는 코너"로 본다
    snap_ratio: float = 0.5       # 코너 꺾임의 이 비율만큼 실제로 꺾이면 코너를 지난 것으로 본다
    snap_window: float = 2.0      # m, 코너 앞 이 거리 안에서만 당긴다 (S자 굽이 오인 방지)
    snap_hold: float = 0.3        # m, 안 꺾었으면 꼭짓점 뒤 이 거리에서 기다린다
    lateral_gain: float = 0.1     # 벽으로 잰 옆 위치로 d 를 고치는 비율 (스캔당)
    heading_gain: float = 0.1     # 벽으로 잰 방향으로 psi 를 고치는 비율 (스캔당)
    heading_gate_deg: float = 20.0  # 벽으로 잰 방향이 추정과 이보다 다르면 안 고친다 (코너에서 다음 통로 벽을 본 것)
    learn_scale: float = 0.0      # 코너를 지날 때 odom 배율을 배우는 비율. 0 = 끔 (시뮬에서 켜면 나빠졌다: 코너 위치 오차가 배율로 들어간다)
    scale_limits: tuple = (0.8, 1.25)
    fix_gain: float = 0.3         # 코너 앞 안쪽 벽 끝으로 s 를 고치는 비율 (스캔당)
    fix_window: float = 3.0       # m, 코너 중심 앞 이 거리 안에서만 고친다
    fix_gate: float = 1.5         # m, 잰 값이 추정과 이보다 많이 다르면 버린다
    lateral_width_tol: float = 0.25  # m, 잰 통로 폭이 기억한 폭과 이 이상 다르면 고치지 않는다 (박스·코너)


@dataclass(frozen=True)
class Course:
    """덕트 구간 가운데 선. legs 로 만든다 (course_from_legs)."""

    points: np.ndarray            # (K+1, 2) 꼭짓점
    s_at: np.ndarray              # (K+1,) 각 꼭짓점까지의 길이
    turns: np.ndarray             # (K+1,) 각 꼭짓점에서 꺾는 각 (rad, 왼쪽 +). 처음과 끝은 0
    widths: np.ndarray            # (K,) 각 구간의 통로 폭 (m)

    @property
    def length(self):
        return float(self.s_at[-1])


@dataclass(frozen=True)
class CourseState:
    active: bool = False
    s: float = 0.0
    d: float = 0.0
    psi: float = 0.0
    k: int = 0                    # 다음 꼭짓점 번호 (아직 안 지난 첫 꼭짓점)
    scale: float = 1.0            # odom 거리 배율 추정 (odom 거리 / 실제 거리). 코너마다 배운다
    odo: float = 0.0              # 마지막 큰 코너(또는 reset) 뒤 odom 이 잰 거리
    s_last: float = 0.0           # 마지막 큰 코너의 s
    yaw_acc: float = 0.0          # 마지막 큰 코너 뒤 자이로만 쌓은 회전 (벽 보정 안 함). 코너 확인에 쓴다


def course_from_legs(legs):
    """legs: [[길이 m, 끝에서 꺾는 각 deg(왼쪽 +), 폭 m], ...] → Course. 첫 구간은 +x 방향.

    예: 덕트 위쪽 직선 6.5 m 뒤 왼쪽 90°, 왼쪽 변 8 m 뒤 왼쪽 90°, 아래쪽 6.5 m
        [[6.5, 90, 1.05], [8.0, 90, 1.2], [6.5, 0, 1.2]]
    """
    pts, heading, turns = [np.zeros(2)], 0.0, [0.0]
    for length, turn_deg, _ in legs:
        pts.append(pts[-1] + length * np.array([np.cos(heading), np.sin(heading)]))
        heading += np.radians(turn_deg)
        turns.append(np.radians(turn_deg))
    turns[-1] = 0.0
    pts = np.array(pts)
    seg = np.hypot(*(pts[1:] - pts[:-1]).T)
    return Course(pts, np.concatenate([[0.0], np.cumsum(seg)]), np.array(turns),
                  np.array([w for _, _, w in legs], dtype=float))


def course_state_from_pose(course, x, y, yaw):
    """코스 좌표계(첫 구간 +x, 입구 원점)의 참 위치로 상태를 만든다. 시뮬의 '완벽한 코스 기억' 비교용."""
    pts = course.points
    seg = pts[1:] - pts[:-1]
    lens = np.hypot(*seg.T)
    t = np.clip(((np.array([x, y]) - pts[:-1]) * seg).sum(1) / lens ** 2, 0.0, 1.0)
    proj = pts[:-1] + seg * t[:, None]
    i = int(np.argmin(np.hypot(*(proj - [x, y]).T)))
    tan = seg[i] / lens[i]
    rel = np.array([x, y]) - proj[i]
    d = float(-tan[1] * rel[0] + tan[0] * rel[1])
    psi = float((yaw - np.arctan2(tan[1], tan[0]) + np.pi) % (2 * np.pi) - np.pi)
    s = float(course.s_at[i] + t[i] * lens[i])
    return CourseState(s <= course.length, s, d, psi, i + 1)


def course_reset(course, d=0.0, psi=0.0, scale=1.0):
    """덕트 입구에서 부른다. d, psi 를 알면 넣는다 (모르면 0). scale 은 지난 바퀴에서 배운 값을 넘겨도 된다."""
    return CourseState(True, 0.0, float(d), float(psi), 1, float(scale), 0.0, 0.0, 0.0)


def _tangent(course, s):
    i = int(np.clip(np.searchsorted(course.s_at, s, side='right') - 1, 0, len(course.points) - 2))
    seg = course.points[i + 1] - course.points[i]
    return i, seg / np.hypot(*seg)


def course_step(state, course, ds, dyaw, wall=None, p=CourseParams()):
    """odom 이동 ds (m), 자이로 회전 dyaw (rad) 로 한 스텝 민다.

    wall: corridor_pose 결과 (옆 위치, 통로 폭, 방향) 또는 None. 직선 구간에서 d 와 psi 를 고친다.
    """
    if not state.active:
        return state
    s, d, psi, k = state.s, state.d, state.psi + dyaw, state.k
    scale, odo, s_last, yaw_acc = state.scale, state.odo + ds, state.s_last, state.yaw_acc + dyaw
    ds = ds / scale
    s_new = s + ds * np.cos(psi)
    d += ds * np.sin(psi)
    snap = np.radians(p.snap_turn_deg)
    while k < len(course.points) - 1:
        turn, s_k = course.turns[k], course.s_at[k]
        big = abs(turn) >= snap
        turned = big and np.sign(yaw_acc) == np.sign(turn) and abs(yaw_acc) >= p.snap_ratio * abs(turn)
        if big and turned and s_new >= s_k - p.snap_window:
            s_new = max(s_new, s_k)               # 차가 먼저 꺾었다: 꼭짓점으로 당긴다
        elif big and s_new >= s_k:
            s_new = min(s_new, s_k + p.snap_hold)  # 거리만 찼다: 꺾을 때까지 기다린다
            break
        if s_new < s_k:
            break
        # 꼭짓점을 지난다: 새 구간 기준으로 바꾼다
        psi -= turn
        if big:
            d = 0.0 if abs(d) > course.widths[min(k, len(course.widths) - 1)] / 2 else d
            if p.learn_scale > 0 and s_k - s_last > 2.0:   # 코너 사이 odom 거리 / 기억한 길이
                meas = float(np.clip(odo / (s_k - s_last), *p.scale_limits))
                scale += p.learn_scale * (meas - scale)
            odo, s_last = 0.0, s_k
            yaw_acc -= turn
        k += 1
    if wall is not None:
        lateral, width, psi_meas = wall
        i = min(max(k - 1, 0), len(course.widths) - 1)
        near_corner = k < len(course.points) - 1 and course.s_at[k] - s_new < 0.5
        if abs(width - course.widths[i]) <= p.lateral_width_tol and not near_corner:
            d += p.lateral_gain * (lateral - d)
            if abs(psi_meas - psi) <= np.radians(p.heading_gate_deg):
                psi += p.heading_gain * (psi_meas - psi)
    active = s_new <= course.length
    return CourseState(active, float(s_new), float(d), float(psi), k, float(scale), float(odo), float(s_last),
                       float(yaw_acc))


def course_goal(state, course, p=CourseParams()):
    """goal (x, y) 를 차 기준(후륜축, x 전방, y 왼쪽)으로. 덕트 밖이면 None."""
    if not state.active:
        return None
    i, t = _tangent(course, state.s)
    n = np.array([-t[1], t[0]])
    pos = course.points[i] + t * (state.s - course.s_at[i]) + n * state.d
    yaw = np.arctan2(t[1], t[0]) + state.psi
    s_goal = min(state.s + p.look, course.length)
    j, tj = _tangent(course, s_goal)
    goal = course.points[j] + tj * (s_goal - course.s_at[j])
    dx, dy = goal - pos
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([c * dx + s * dy, -s * dx + c * dy])


def corridor_pose(ranges, angles, lidar_x, x_range=(-0.2, 1.0), min_points=15, max_resid=0.03):
    """좌우 벽에 직선을 맞춰 통로 안에서 차의 (옆 위치, 통로 폭, 방향) 을 잰다. 못 재면 None.

    옆 위치: 통로 가운데에서 왼쪽 +. 방향: 통로 방향에 대한 차의 방향 (왼쪽 +).
    점은 후륜축 기준 x_range 안, 좌우 각 0.15 m 바깥만 쓴다. 직선에서 평균 max_resid 이상 벗어나면
    (코너, 박스, 움푹한 곳) 그쪽은 못 잰 것으로 본다.
    """
    ranges = np.asarray(ranges, dtype=float)
    angles = np.asarray(angles, dtype=float)
    ok = np.isfinite(ranges) & (ranges > 0)
    x = lidar_x + ranges[ok] * np.cos(angles[ok])
    y = ranges[ok] * np.sin(angles[ok])
    keep = (x >= x_range[0]) & (x <= x_range[1])
    fits = []
    for side in (1.0, -1.0):
        m = keep & (side * y > 0.15) & (side * y < 1.0)
        if m.sum() < min_points:
            return None
        a, b = np.polyfit(x[m], y[m], 1)
        if np.mean(np.abs(a * x[m] + b - y[m])) > max_resid:
            return None
        fits.append((a, b))
    (al, bl), (ar, br) = fits
    ang = np.arctan((al + ar) / 2.0)          # 통로가 차에 대해 기운 각
    width = (bl - br) * np.cos(ang)
    lateral = -(bl + br) / 2.0 * np.cos(ang)
    return float(lateral), float(width), float(-ang)


def corner_opening(ranges, angles, lidar_x, side, wall_dist, beyond=0.3, x_max=2.5, min_beams=5):
    """꺾을 쪽(side: 왼쪽 +1, 오른쪽 −1) 벽이 끊기기 시작하는 곳의 x (후륜축 기준, m). 못 찾으면 None.

    그 쪽 벽선(차에서 wall_dist 떨어진 직선) 너머 beyond 이상에서 돌아온 빔은 벽이 없는 곳을 지났다.
    그런 빔이 벽선을 지나는 x 중 앞에서 10 % 값을 쓴다. 검은 덕트에서 빔이 빠져도 "돌아온 빔"만 쓰므로
    벽이 끊긴 것처럼 보이지 않는다. 코너 바깥이 움푹해도 안쪽 벽만 보므로 영향이 없다.
    """
    ranges = np.asarray(ranges, dtype=float)
    angles = np.asarray(angles, dtype=float)
    sin = side * np.sin(angles)
    ok = np.isfinite(ranges) & (ranges > 0) & (sin > 0.05)
    y_side = ranges * sin
    far = ok & (y_side > wall_dist + beyond)
    if far.sum() < min_beams:
        return None
    x_cross = lidar_x + wall_dist * np.cos(angles[far]) / sin[far]
    x_cross = x_cross[(x_cross > 0.0) & (x_cross < x_max)]
    if x_cross.size < min_beams:
        return None
    return float(np.percentile(x_cross, 10))


def course_corner_fix(state, course, ranges, angles, lidar_x, p=CourseParams()):
    """다음 큰 코너 앞에서, 안쪽 벽이 끊기는 곳을 보고 s(코너까지 남은 거리)를 고친다.

    odom 거리 오차(배율 ±10 %)는 코너 앞에서 0.5 m 넘게 쌓인다. 오른쪽 13° 로는 그만큼 늦거나 이르면 못 꺾는다.
    직각 코너에서 안쪽 벽은 코너 중심보다 (다음 통로 폭 / 2) 앞에서 끝난다.
    """
    k = state.k
    if not state.active or k >= len(course.points) - 1:
        return state
    turn = course.turns[k]
    if abs(turn) < np.radians(p.snap_turn_deg) or course.s_at[k] - state.s > p.fix_window:
        return state
    side = 1.0 if turn > 0 else -1.0
    w = course.widths[min(k - 1, len(course.widths) - 1)]
    wall_dist = w / 2.0 - side * state.d
    x_open = corner_opening(ranges, angles, lidar_x, side, max(wall_dist, 0.2))
    if x_open is None or x_open < 0.3:
        return state
    w_next = course.widths[min(k, len(course.widths) - 1)]
    s_meas = course.s_at[k] - w_next / 2.0 - x_open
    if abs(s_meas - state.s) > p.fix_gate:
        return state
    return dataclasses.replace(state, s=float(state.s + p.fix_gain * (s_meas - state.s)))
