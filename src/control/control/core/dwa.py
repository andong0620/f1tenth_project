"""DWA (Dynamic Window Approach) 의 Ackermann 판: 차가 실제로 그릴 수 있는 원호만 후보로 놓고 고른다.

Follow the Gap 은 "가장 깊은 틈" 방향을 고르고, 그 방향으로 정말 갈 수 있는지는 보지 않는다.
12/1 실차(1201_2025, 54.8 s)에서 통로가 바깥쪽으로 움푹 넓어진 오른쪽 코너를 만나자
차가 그 움푹한 곳(안에 박스)으로 들어가 오른쪽 최대 조향 13° 로는 빠져나오지 못했다.

여기서는 후보마다 차 몸통이 지나갈 길을 직접 그려 보고 고른다.
1. 지연(latency) 동안은 지금 조향으로 간다. 그 뒤 조향 변화율만큼 걸려 새 조향에 닿는다.
2. 1단 원호: 후보 조향 δ1 으로 commit_dist 만큼 간다. 좌우 한계가 다르다 (왼쪽 20°, 오른쪽 13°).
3. 2단 원호: 1단 끝에서 다시 n_branch 개로 갈라 horizon 까지 간다.
   "1단은 안전한데 그 뒤로는 어디로 가도 막히는" 후보(막다른 곳)를 여기서 걸러낸다.
4. 점수: 여유 거리(최솟값과 경로 평균) + 2단까지 막히지 않은 길이 + 끝에서 정면으로 트인 거리 + 앞으로 간 거리 − 조향 변화.

무효 빔(검은 덕트에서 TEA 빔이 안 돌아오는 것)은 unknown_range 에 장애물이 있는 것으로 본다.
빈 곳으로 보면 벽 쪽 원호가 안전해 보이고, 0 으로 보면 앞이 다 막혀 보인다.

좌표: 스캔은 LiDAR 기준 REP-103 (x 전방, y 왼쪽 +, 각도 반시계 +), 무효는 NaN.
원호와 출력 목표점은 후륜축(base_link) 기준. LiDAR 는 후륜축에서 lidar_x 앞.
rclpy 를 import 하지 않는다. numpy 와 OpenCV 만 쓴다. (팀 규칙 1)
OpenCV 가 있으면 장애물 점으로 거리 지도(distance transform)를 한 번 만들어 원호 검사를 빠르게 한다.
"""
from dataclasses import dataclass, field, replace

import numpy as np

try:
    import cv2
except ImportError:  # OpenCV 가 없으면 점과의 거리를 직접 계산한다 (느리다)
    cv2 = None


@dataclass(frozen=True)
class DwaParams:
    """dwa 파라미터. 값은 config/dwa.yaml 에 있다."""

    # 차량 (12/1 컨트롤 담당 실측)
    wheelbase: float = 0.323          # m
    lidar_x: float = 0.27             # m, 후륜축 → LiDAR. 실측 전 임시값 (mount.yaml 과 맞춘다)
    max_steer_left_deg: float = 20.0  # 왼쪽 최대 조향
    max_steer_right_deg: float = 13.0  # 오른쪽 최대 조향 (서보 상한 0.85 때문)
    body_circles_x: tuple = (0.06, 0.17, 0.28)  # m, 몸통을 덮는 원의 중심 x (후륜축 기준)
    body_radius: float = 0.16         # m, 원 반지름. 차폭 0.288 의 절반 + 여유 1.6 cm

    # 후보 궤적
    n_steer: int = 15                 # 1단 조향 후보 수
    n_branch: int = 7                 # 2단 조향 후보 수
    commit_dist: float = 0.6          # m, 1단 원호 길이
    horizon: float = 1.8              # m, 1단 + 2단 길이. 오른쪽 0.5 m 비키는 데 전진 약 1.4 m 가 든다
    step: float = 0.05                # m, 원호 위 점 간격
    latency: float = 0.25             # s, 명령 → 바퀴. 이 동안은 지금 조향
    max_steer_rate_deg: float = 180.0  # °/s, 서보 변화율. 0 이면 바로 바뀐다고 본다
    plan_speed: float = 0.7           # m/s, 지연 구간 길이 계산용 속도 (odom 이 없을 때)

    # 스캔 → 장애물 점
    max_range: float = 3.0            # m, 이보다 먼 점은 버린다
    unknown_range: float = 2.6        # m, 무효 빔을 이 거리의 장애물로 본다. 0 이면 무효 빔을 버린다
    #   horizon 끝에서 차 앞끝이 닿는 거리(약 horizon + 0.45 m)보다 멀어야 한다. 가까우면 덕트에서
    #   정면 빔이 빠질 때(1201_2018: 1.2 m 밖 거의 무효) 앞이 막힌 것으로 보여 늘 멈춘다.
    fov_deg: float = 240.0            # 쓸 시야각. 뒤쪽 점은 원호와 안 겹친다
    voxel: float = 0.04               # m, 점을 이 격자로 솎는다 (연산량)
    grid_res: float = 0.02            # m, 거리 지도 격자 (OpenCV 있을 때)

    # 점수
    clear_cap: float = 0.4            # m, 여유 거리는 이 이상이면 같은 점수
    clear_mean_ratio: float = 0.5     # 여유 점수 = (1−r)·최솟값 + r·경로 평균. 평균이 있어야 치우친 차가 가운데로 돌아온다
    free_cap: float = 2.5             # m, 끝에서 정면 트인 거리 상한
    probe_half_width: float = 0.2     # m, 끝에서 정면을 볼 띠의 반폭
    max_end_heading_deg: float = 90.0   # 원호 끝 방향이 처음보다 이 이상 돌아가 있으면 끝의 트인 거리를 세지 않는다
    w_clear: float = 1.0
    w_path: float = 2.0               # 2단까지 막히지 않은 비율
    w_end_free: float = 1.5           # 끝에서 정면으로 트인 거리 (막다른 곳 벌점)
    w_progress: float = 0.8           # 처음 방향으로 간 거리
    w_smooth: float = 0.3             # 지난 조향과의 차이
    w_goal: float = 3.0               # 목표점(goal)이 주어졌을 때: 그쪽으로 가까워진 거리
    min_free: float = 0.25            # m, 고른 원호가 이보다 짧게 막히면 valid=False (멈춤)

    # 출력
    target_dist: float = 0.8          # m, 목표점: 고른 1단 원호를 현재 위치에서 이 길이만큼 간 점
    front_half_deg: float = 10.0      # clearance 를 잴 정면 범위
    min_speed: float = 0.4            # m/s (follow_dwa 에서만)
    max_speed: float = 0.7
    slow_dist: float = 0.6            # m, 고른 길의 막히지 않은 길이가 이 이하면 min_speed
    fast_dist: float = 1.8
    # ---- 고속 (fast 브랜치, 12/7). 모두 0 이면 꺼진다 (예전 동작)
    max_lat_accel: float = 0.0        # m/s², 코너에서 쓸 옆 가속도. 속도에 따라 조향 후보를 줄이고 코너 속도를 정한다
    brake_decel: float = 0.0          # m/s², 계획에 쓸 감속. 막힌 곳 앞에서 서고, 코너 앞에서 줄일 수 있는 속도
    stop_margin: float = 0.3          # m, 막힌 곳 앞에 남길 거리
    horizon_time: float = 0.0         # s, horizon 을 속도 × 이 시간 이상으로 늘린다 (max_range 를 넘지 않게)
    commit_time: float = 0.0          # s, commit_dist 를 속도 × 이 시간 이상으로. 길어야 2단(코너) 전에 줄일 거리가 생긴다
    corner_radius: float = 0.84       # m, 코스 기억의 큰 코너를 돌 반지름 (21° 최소 반경). 코너 속도 = sqrt(옆 가속도 × 반지름)
    clear_slow: float = 0.0           # m, 고른 길 1단의 최소 여유가 이 이하면 min_speed. clear_fast 와 같으면 끔
    clear_fast: float = 0.0           # m, 이 이상이면 max_speed. 그 사이는 직선 (박스 옆을 빠르게 스치지 않게)


@dataclass
class DwaResult:
    """고른 결과와 그림용 정보."""

    valid: bool
    steer: float                      # rad, 고른 1단 조향 (왼쪽 +)
    free_len: float                   # m, 고른 길(지연+1단+최선 2단)의 막히지 않은 길이
    clearance: float                  # m, 정면 ±front_half_deg 최솟값 (팀 LocalPath 와 같은 뜻)
    target: np.ndarray                # (2,) 목표점 x, y (후륜축 기준)
    steers: np.ndarray = field(default_factory=lambda: np.empty(0))   # 1단 후보
    scores: np.ndarray = field(default_factory=lambda: np.empty(0))   # 후보 점수 (불가는 -inf)
    paths: list = field(default_factory=list)   # 후보별 (지연+1단+최선 2단) 경로 (K, 3) x, y, yaw
    points: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))  # 쓴 장애물 점
    tail_steer: float = 0.0           # rad, 고른 길의 2단 조향 (속도 계획에 쓴다)
    horizon: float = 0.0              # m, 이번에 쓴 horizon
    stem_clear: float = float('inf')  # m, 고른 길 1단(지연+commit)의 최소 여유


# ---------------------------------------------------------------- 기하

def arc(x0, y0, th0, kappa, length, step):
    """(x0, y0, th0) 에서 곡률 kappa 로 length 만큼 간 원호 위의 점들 (첫 점 제외). (K, 3)"""
    n = max(1, int(np.ceil(length / step)))
    s = np.linspace(length / n, length, n)
    th = th0 + kappa * s
    if abs(kappa) < 1e-9:
        x = x0 + s * np.cos(th0)
        y = y0 + s * np.sin(th0)
    else:
        x = x0 + (np.sin(th) - np.sin(th0)) / kappa
        y = y0 - (np.cos(th) - np.cos(th0)) / kappa
    return np.stack([x, y, th], axis=1)


def steer_to_kappa(steer, wheelbase):
    return np.tan(steer) / wheelbase


def scan_points(ranges, angles, p):
    """스캔 → 후륜축 기준 장애물 점 (N, 2). 무효 빔은 unknown_range 에 둔다. 격자로 솎는다."""
    ranges = np.asarray(ranges, dtype=float)
    angles = np.asarray(angles, dtype=float)
    keep = np.abs(angles) <= np.radians(p.fov_deg) / 2.0
    r, a = ranges[keep], angles[keep]
    valid = np.isfinite(r) & (r > 0.0)
    rr = np.where(valid, r, p.unknown_range if p.unknown_range > 0 else np.nan)
    use = np.isfinite(rr) & (rr <= p.max_range)
    pts = np.stack([p.lidar_x + rr[use] * np.cos(a[use]), rr[use] * np.sin(a[use])], axis=1)
    if len(pts) and p.voxel > 0:
        _, idx = np.unique(np.round(pts / p.voxel).astype(np.int64), axis=0, return_index=True)
        pts = pts[np.sort(idx)]
    return pts


def carry_points(points, dx, dy, dyaw):
    """지난 프레임의 점을 차가 (dx, dy, dyaw) 만큼 움직인 뒤의 좌표로 옮긴다.

    노드가 최근 몇 장의 스캔을 기억해 드롭아웃을 메울 때 쓴다. dx, dy 는 지난 프레임 기준 이동.
    """
    pts = np.asarray(points, dtype=float).reshape(-1, 2) - np.array([dx, dy])
    c, s = np.cos(-dyaw), np.sin(-dyaw)
    return np.stack([c * pts[:, 0] - s * pts[:, 1], s * pts[:, 0] + c * pts[:, 1]], axis=1)


def distance_field(points, p):
    """장애물 점 → 격자마다 가장 가까운 점까지 거리 (m). OpenCV 가 없거나 점이 없으면 None.

    Returns: (field, x0, y0, res). field[i, j] 는 (x0 + j·res, y0 + i·res) 의 거리.
    """
    if cv2 is None or len(points) == 0:
        return None
    res = p.grid_res
    reach = p.max_range + 1.0
    x0, y0 = -1.0, -reach
    w, h = int(np.ceil((reach - x0) / res)) + 1, int(np.ceil(2 * reach / res)) + 1
    occ = np.full((h, w), 255, dtype=np.uint8)
    j = np.clip(np.round((points[:, 0] - x0) / res).astype(int), 0, w - 1)
    i = np.clip(np.round((points[:, 1] - y0) / res).astype(int), 0, h - 1)
    occ[i, j] = 0
    field = cv2.distanceTransform(occ, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * res
    return field, x0, y0, res


def clearance_along(poses, points, p, field=None):
    """경로 위 자세마다 몸통 원과 가장 가까운 점까지의 여유 (m). 음수면 부딪힌다. (K,)"""
    if len(points) == 0:
        return np.full(len(poses), np.inf)
    cx = np.asarray(p.body_circles_x, dtype=float)
    c, s = np.cos(poses[:, 2])[:, None], np.sin(poses[:, 2])[:, None]
    centers = np.stack([poses[:, 0:1] + c * cx, poses[:, 1:2] + s * cx], axis=2).reshape(-1, 2)
    if field is not None:
        grid, x0, y0, res = field
        h, w = grid.shape
        j = np.round((centers[:, 0] - x0) / res).astype(int)
        i = np.round((centers[:, 1] - y0) / res).astype(int)
        inside = (j >= 0) & (j < w) & (i >= 0) & (i < h)
        d = np.full(len(centers), p.max_range)
        d[inside] = grid[i[inside], j[inside]]
    else:
        d = np.sqrt(((centers[:, None, :] - points[None, :, :]) ** 2).sum(axis=2).min(axis=1))
    return d.reshape(len(poses), len(cx)).min(axis=1) - p.body_radius


def free_length(clear, step):
    """처음으로 부딪히기 전까지의 길이 (m)."""
    hit = np.flatnonzero(clear < 0.0)
    return (hit[0] if len(hit) else len(clear)) * step


def probe_ahead(pose, points, p):
    """pose 에서 정면 방향, 반폭 probe_half_width 띠 안의 가장 가까운 점까지 거리. 상한 free_cap."""
    if len(points) == 0:
        return p.free_cap
    d = points - pose[:2]
    c, s = np.cos(pose[2]), np.sin(pose[2])
    along = c * d[:, 0] + s * d[:, 1]
    side = -s * d[:, 0] + c * d[:, 1]
    inside = (along > 0.0) & (np.abs(side) <= p.probe_half_width)
    return float(min(along[inside].min(), p.free_cap)) if inside.any() else p.free_cap


# ---------------------------------------------------------------- 선택

def steer_candidates(n, p):
    """오른쪽 한계 ~ 왼쪽 한계를 n 개로. 직진(0)을 꼭 넣고, 좌우는 한계에 비례해 나눈다."""
    left, right = np.radians(p.max_steer_left_deg), np.radians(p.max_steer_right_deg)
    n_left = int(round((n - 1) * left / (left + right)))
    n_right = max(n - 1 - n_left, 1)
    n_left = max(n_left, 1)
    return np.concatenate([np.linspace(-right, 0.0, n_right + 1)[:-1], [0.0],
                           np.linspace(0.0, left, n_left + 1)[1:]])


def lead_in(prev_steer, steer, speed, p):
    """지연 + 조향 변화 구간. (K, 3) 자세. 첫 점은 원점."""
    start = np.zeros((1, 3))
    segs = [start]
    pose = start[0]
    d_lat = max(speed, 0.0) * p.latency
    if d_lat > 1e-6:
        seg = arc(*pose, steer_to_kappa(prev_steer, p.wheelbase), d_lat, p.step)
        segs.append(seg)
        pose = seg[-1]
    if p.max_steer_rate_deg > 0 and abs(steer - prev_steer) > 1e-6:
        d_tr = max(speed, 0.0) * abs(steer - prev_steer) / np.radians(p.max_steer_rate_deg)
        if d_tr > 1e-6:  # 변화 구간은 평균 조향으로 근사
            seg = arc(*pose, steer_to_kappa((steer + prev_steer) / 2.0, p.wheelbase), d_tr, p.step)
            segs.append(seg)
    return np.vstack(segs)


def lat_limit(p, v):
    """속도 v 로 돌 때 옆 가속도가 max_lat_accel 을 넘지 않는 조향 한계로 줄인 p. 끄면 p 그대로."""
    if p.max_lat_accel <= 0.0:
        return p
    v = max(v, p.min_speed, 1e-3)
    lim = np.degrees(np.arctan(p.wheelbase * p.max_lat_accel / v ** 2))
    if lim >= max(p.max_steer_left_deg, p.max_steer_right_deg):
        return p
    return replace(p, max_steer_left_deg=min(p.max_steer_left_deg, lim),
                   max_steer_right_deg=min(p.max_steer_right_deg, lim))


def speed_limited(p, speed):
    """속도에 맞춘 (1단 파라미터, 2단 파라미터). max_lat_accel, horizon_time 이 0 이면 (p, p).

    1단: 지금 속도로 조향한다고 본다. 속도 명령도 같은 지연 뒤에 먹으니, 꺾기 시작할 때 아직 지금 속도다.
    2단: 한계 그대로. 큰 2단을 고르면 plan_speed 가 지금부터 그 곡률의 속도로 줄인다 → 코너 앞에서 미리 감속.
    horizon: 속도 × horizon_time 이 더 길면 늘린다 (max_range 까지).
    """
    v = max(float(speed), 0.0)
    if p.horizon_time > 0.0:
        h = min(max(p.horizon, v * p.horizon_time), p.max_range)
        if h > p.horizon:
            p = replace(p, horizon=h)
    if p.commit_time > 0.0:
        c = min(max(p.commit_dist, v * p.commit_time), p.horizon - 2 * p.step)
        if c > p.commit_dist:
            p = replace(p, commit_dist=c)
    if p.max_lat_accel <= 0.0:
        return p, p
    return lat_limit(p, v), p   # 2단은 한계 그대로. 큰 2단을 고르면 plan_speed 가 지금부터 그 코너 속도로 줄인다


def stop_speed(dist, p):
    """dist 안에 서려면 낼 수 있는 속도. 지연 동안 v × latency 를 더 가고, brake_decel 로 선다."""
    d = max(dist - p.stop_margin, 0.0)
    a, t = p.brake_decel, p.latency
    return float(-a * t + np.sqrt((a * t) ** 2 + 2.0 * a * d))   # v t + v²/(2a) = d 의 양의 해


def plan_speed(r, p, corner_dist=None, speed=0.0):
    """고른 길로 낼 속도 상한. max_lat_accel, brake_decel 이 0 이면 inf (예전 speed_from_front 만 쓴다).

    1. 고른 길의 곡률 (1단, 2단 모두): v <= sqrt(옆 가속도 / 곡률).
    2. 막힌 곳: 고른 길의 막히지 않은 길이 안에 설 수 있게. 좁은 틈: 1단 최소 여유로 clear_slow~clear_fast 사이 보간.
    3. 코스 기억의 다음 큰 코너까지 거리(corner_dist): 코너 속도 sqrt(옆 가속도 × corner_radius) 까지 그 앞에서 줄일 수 있게.
       라이다는 3 m 안만 보니, 빠를 때 코너를 일찍 아는 것은 코스 기억뿐이다.
    """
    if p.max_lat_accel <= 0.0 or p.brake_decel <= 0.0:
        return float('inf')
    p = speed_limited(p, speed or 0.0)[0]   # select 와 같은 commit_dist
    a, b = p.max_lat_accel, p.brake_decel
    def curve_speed(steer):
        k = abs(steer_to_kappa(steer, p.wheelbase))
        return float('inf') if k < 1e-6 else float(np.sqrt(a / k))
    v = curve_speed(r.steer)
    # 2단 곡률은 "나중에 줄이면 된다"고 미루지 않고 지금 맞춘다. 미루면 다음 스캔도 같은 계산으로 또 미뤄서
    # (지평선이 차와 같이 앞으로 간다) 1단이 막힐 때까지 안 줄였다 (시뮬 2.0 m/s, S자 굽이에서 충돌).
    v = min(v, curve_speed(r.tail_steer))
    v = min(v, stop_speed(r.free_len, p))
    if p.clear_fast > p.clear_slow:   # 좁은 틈(박스 옆, 벽에 붙음)은 천천히. 빠르면 지연 동안 0.5 m 를 가 버린다
        v = min(v, float(np.interp(r.stem_clear, [p.clear_slow, p.clear_fast], [p.min_speed, p.max_speed])))
    if corner_dist is not None and np.isfinite(corner_dist):
        v_c = float(np.sqrt(a * p.corner_radius))
        d = max(corner_dist - p.corner_radius, 0.0)   # 꼭짓점보다 반지름만큼 앞에서 꺾기 시작한다
        v = min(v, float(np.sqrt(v_c ** 2 + 2.0 * b * d)))
    return v


def select(ranges, angles, p, prev_steer=0.0, speed=None, extra_points=None, goal=None):
    """스캔 하나로 1단 조향을 고른다. DwaResult 를 돌려준다.

    goal: 후륜축 기준 (x, y) 점 또는 None. 주면 "그 점에 가까워진 거리"를 점수에 더한다.
      지역 계획만으로는 코너 바깥의 움푹한 곳과 진짜 출구를 구분할 수 없다 (둘 다 빈 공간이다).
      통로 방향(팀 wall.corridor_heading), 코너 방향, 트랙 경로 같은 "어디로 가야 하는지"를 여기로 넣는다.
    """
    ranges = np.asarray(ranges, dtype=float)
    angles = np.asarray(angles, dtype=float)
    pts = scan_points(ranges, angles, p)
    # 트인 거리(probe_ahead)는 실제로 돌아온 점만으로 잰다. 무효 빔을 둔 unknown_range 의 가상 벽은 충돌 검사용이다.
    # 가상 벽까지 세면 정확히 직진하는 원호만 그 점들에 걸려 손해를 보고, 살짝 비켜 가는 원호가 이긴다 (12/3 테스트).
    known = scan_points(ranges, angles, replace(p, unknown_range=0.0))
    if extra_points is not None and len(extra_points):
        extra = np.asarray(extra_points, dtype=float).reshape(-1, 2)
        pts, known = np.vstack([pts, extra]), np.vstack([known, extra])
    v = p.plan_speed if speed is None else max(float(speed), 0.0)
    field = distance_field(pts, p)

    front = np.abs(angles) <= np.radians(p.front_half_deg)
    fr = ranges[front]
    fr = fr[np.isfinite(fr) & (fr > 0)]
    clearance = float(fr.min()) if len(fr) else float('inf')

    p, p_tail = speed_limited(p, v)
    steers = steer_candidates(p.n_steer, p)
    branches = steer_candidates(p.n_branch, p_tail)
    branch_len = max(p.horizon - p.commit_dist, p.step)
    tail_steers = np.zeros(len(steers))
    stem_clears = np.full(len(steers), np.inf)
    scores = np.full(len(steers), -np.inf)
    free = np.zeros(len(steers))
    paths = []
    steer_span = np.radians(p.max_steer_left_deg + p.max_steer_right_deg)
    for k, d1 in enumerate(steers):
        head = lead_in(prev_steer, d1, v, p)
        first = arc(*head[-1], steer_to_kappa(d1, p.wheelbase), p.commit_dist, p.step)
        stem = np.vstack([head, first])
        c_stem = clearance_along(stem, pts, p, field)
        stem_free = free_length(c_stem, p.step)
        stem_clears[k] = float(c_stem.min()) if len(c_stem) else np.inf
        best, best_path, best_free = -np.inf, stem, stem_free
        if stem_free >= len(stem) * p.step - 1e-9:      # 1단까지 안 부딪힐 때만 2단을 본다
            for d2 in branches:
                tail = arc(*stem[-1], steer_to_kappa(d2, p.wheelbase), branch_len, p.step)
                c_tail = clearance_along(tail, pts, p, field)
                t_free = free_length(c_tail, p.step)
                ratio = t_free / branch_len
                end = tail[min(len(tail) - 1, max(0, int(round(t_free / p.step)) - 1))]
                # 조향을 크게 주면 horizon 안에서 U 자로 말린다 (21° 로 1.8 m = 123°). 뒤를 향한 끝은 넓은 곳(움푹한 곳)을
                # 보고 트였다고 착각하니, 끝 방향이 max_end_heading_deg 를 넘으면 트인 거리를 주지 않는다 (12/7).
                ahead = ratio >= 1.0 and abs(end[2]) <= np.radians(p.max_end_heading_deg)
                end_free = probe_ahead(end, known, p) if ahead else 0.0
                along = np.concatenate([c_stem, c_tail[:max(1, int(t_free / p.step))]])
                capped = np.clip(along, 0.0, p.clear_cap)
                clear = (1.0 - p.clear_mean_ratio) * capped.min() + p.clear_mean_ratio * capped.mean()
                val = (p.w_clear * clear / p.clear_cap
                       + p.w_path * ratio
                       + p.w_end_free * end_free / p.free_cap
                       + p.w_progress * max(end[0], 0.0) / p.horizon)
                if goal is not None:
                    g = np.asarray(goal, dtype=float)
                    val += p.w_goal * (np.hypot(*g) - np.hypot(*(g - end[:2]))) / p.horizon
                if val > best:
                    best, best_path, best_free = val, np.vstack([stem, tail]), stem_free + t_free
                    tail_steers[k] = d2
        paths.append(best_path)
        free[k] = best_free
        if np.isfinite(best):
            scores[k] = best - p.w_smooth * abs(d1 - prev_steer) / steer_span

    if np.isfinite(scores).any():
        k = int(np.argmax(scores))
    else:  # 다 부딪힌다: 가장 멀리 가는 것
        k = int(np.argmax(free))
    steer = float(steers[k])
    valid = bool(free[k] >= p.min_free)
    tgt = arc(0.0, 0.0, 0.0, steer_to_kappa(steer, p.wheelbase), p.target_dist, p.target_dist)[-1, :2]
    return DwaResult(valid, steer, float(free[k]), clearance, tgt, steers, scores, paths, pts,
                     float(tail_steers[k]), float(p.horizon), float(stem_clears[k]))


def plan_dwa(ranges, angles, p, prev_steer=0.0, speed=None, extra_points=None, goal=None):
    """팀 local_planner 와 같은 꼴: (valid, xs, ys, clearance).

    xs, ys 는 목표점 하나. 고른 원호를 target_dist 만큼 간 점이라, pure pursuit 이 이 점을 따라가면
    고른 조향과 같은 곡률이 나온다. 막히면 valid=False, 빈 배열 (control 이 차를 세운다).
    """
    r = select(ranges, angles, p, prev_steer, speed, extra_points, goal)
    if not r.valid:
        return False, np.empty(0), np.empty(0), r.clearance
    return True, r.target[:1].copy(), r.target[1:2].copy(), r.clearance


def follow_dwa(ranges, angles, p, prev_steer=0.0, speed=None, extra_points=None, goal=None, corner_dist=None):
    """이 레포의 follow_gap 과 같은 꼴: (조향각, 속도). 막히면 (지난 조향, 0).

    corner_dist: 코스 기억이 아는 다음 큰 코너까지 거리 (m) 또는 None. plan_speed 참고.
    """
    from control.core.gap import speed_from_front  # 팀 레포로 옮길 때 plan_dwa 만 쓰면 control 의존이 없다
    r = select(ranges, angles, p, prev_steer, speed, extra_points, goal)
    if not r.valid:
        return float(prev_steer), 0.0
    v = speed_from_front(r.free_len, p.min_speed, p.max_speed, p.slow_dist, p.fast_dist)
    if p.max_lat_accel > 0.0 and p.brake_decel > 0.0:
        # 곡률·코너 상한은 min_speed 아래로 내리지 않는다 (모터 최솟값). 막힌 곳 앞에서 서는 것만 그 아래로 간다
        v = min(max(min(v, plan_speed(r, p, corner_dist, speed)), p.min_speed), stop_speed(r.free_len, p))
    return r.steer, v
