"""YDLIDAR TEA 실차 점검용 계산 함수. rclpy import 금지 (ROS 없이 pytest 로 시험한다).

근거
- TEA 사용자 매뉴얼 (EAI, DOC#01.13.005502, 2023-08 v1.0 / 2025-06 v1.1)
  · 이더넷(TCP) 연결, 기본 IP 192.168.0.11 / 255.255.255.0, TCP 포트 8090 (launch 의 baudrate)
  · lidar_type 0 (TOF), device_type 1 (TCP), frequency 20 Hz, 전원 12 V
  · ROS 좌표: 오른손 법칙, 0° = 정면, +90° = 왼쪽, -90° = 오른쪽, ±180° = 뒤 (REP-103 과 같다)
- TEA 데이터시트 (팀 tea.yaml 주석): 측정 30 kHz, 회전 10/20/30 Hz, 시야 300°(±150°),
  거리 0.05~25 m, 정확도 ±3 cm. 0° 방향의 반대(케이블 쪽) 60° 가 사각이다.

tools/tea_check.py (ROS 노드) 가 /scan 을 받아 아래 함수들로 판정한다.
"""
from dataclasses import dataclass, field

import numpy as np

# ── TEA 사양 ─────────────────────────────────────────────────────────────
SAMPLE_HZ = 30000.0      # 측정 주파수 (점/초)
FOV_DEG = 300.0          # 시야각 (±150°)
RANGE_MIN = 0.05         # m
RANGE_MAX = 25.0         # m
ACCURACY = 0.03          # m (±3 cm)


def expected_resolution_deg(freq_hz):
    """회전 주파수에서 빔 간격 (°). 20 Hz → 0.24°."""
    return 360.0 * freq_hz / SAMPLE_HZ


def expected_points(freq_hz, fov_deg=FOV_DEG):
    """시야 안의 점 개수. 20 Hz, 300° → 1250점."""
    return fov_deg / expected_resolution_deg(freq_hz)


def scan_angles(angle_min, angle_increment, n):
    """LaserScan 헤더로 각 빔의 각도(rad) 배열을 만든다."""
    return angle_min + angle_increment * np.arange(n)


def valid_mask(ranges, range_min=RANGE_MIN, range_max=RANGE_MAX):
    """유효한 빔: 유한하고 range_min~range_max 안. 드라이버는 무효 빔을 0.0 으로 낸다."""
    r = np.asarray(ranges, dtype=float)
    return np.isfinite(r) & (r >= range_min) & (r <= range_max)


# ── 한 장 요약 ───────────────────────────────────────────────────────────
@dataclass
class ScanSummary:
    beams: int
    resolution_deg: float
    span_deg: tuple          # (유효 점의 최소 각도, 최대 각도) °
    valid_ratio: float       # ±150° 안에서 유효한 빔 비율
    sectors: dict = field(default_factory=dict)   # 이름 → 중앙값 거리 (m, 없으면 nan)


SECTORS = {'front': 0.0, 'left': 90.0, 'right': -90.0, 'front_left': 45.0, 'front_right': -45.0}


def sector_median(ranges, angles, center_deg, half_deg=5.0):
    """center_deg ± half_deg 안 유효 빔의 거리 중앙값. 없으면 nan."""
    r = np.asarray(ranges, dtype=float)
    a = np.degrees(np.asarray(angles, dtype=float))
    d = (a - center_deg + 180.0) % 360.0 - 180.0
    sel = (np.abs(d) <= half_deg) & valid_mask(r)
    return float(np.median(r[sel])) if sel.any() else float('nan')


def summarize(ranges, angles):
    """스캔 한 장의 빔 수, 분해능, 유효 각도 범위, 유효 비율, 방향별 거리."""
    r = np.asarray(ranges, dtype=float)
    a = np.asarray(angles, dtype=float)
    ok = valid_mask(r)
    deg = np.degrees(a)
    span = (float(deg[ok].min()), float(deg[ok].max())) if ok.any() else (float('nan'), float('nan'))
    in_fov = np.abs(deg) <= FOV_DEG / 2
    ratio = float(ok[in_fov].mean()) if in_fov.any() else 0.0
    res = float(np.degrees(np.median(np.diff(a)))) if a.size > 1 else float('nan')
    sectors = {k: sector_median(r, a, c) for k, c in SECTORS.items()}
    return ScanSummary(int(r.size), res, span, ratio, sectors)


# ── 주기 ─────────────────────────────────────────────────────────────────
def rate_stats(stamps):
    """수신 시각(초) 배열 → (평균 Hz, 최대 간격 s, 빠진 프레임 수 추정)."""
    t = np.sort(np.asarray(stamps, dtype=float))
    if t.size < 2:
        return float('nan'), float('nan'), 0
    dt = np.diff(t)
    period = float(np.median(dt))
    hz = (t.size - 1) / float(t[-1] - t[0])
    missed = int(np.sum(np.round(dt / period) - 1)) if period > 0 else 0
    return float(hz), float(dt.max()), max(missed, 0)


# ── 방향 시험: 박스 하나를 알려진 방향에 두고 가장 가까운 물체를 찾는다 ─────────
def nearest_object(ranges, angles, max_dist=2.0, fov_deg=FOV_DEG, band=0.05):
    """시야 안에서 가장 가까운 물체의 (각도 °, 거리 m, 점 개수).

    가장 가까운 유효 점을 찾고, 그 거리 + band 안에 있으면서 각도가 이어진 점들을 한 물체로 묶어
    각도는 평균, 거리는 최솟값을 돌려준다. max_dist 안에 없으면 (nan, nan, 0).
    """
    r = np.asarray(ranges, dtype=float)
    deg = np.degrees(np.asarray(angles, dtype=float))
    ok = valid_mask(r) & (np.abs(deg) <= fov_deg / 2) & (r <= max_dist)
    if not ok.any():
        return float('nan'), float('nan'), 0
    idx = np.flatnonzero(ok)
    i0 = idx[np.argmin(r[idx])]
    near = ok & (r <= r[i0] + band)
    lo = hi = i0
    while lo - 1 >= 0 and near[lo - 1]:
        lo -= 1
    while hi + 1 < r.size and near[hi + 1]:
        hi += 1
    seg = slice(lo, hi + 1)
    return float(np.mean(deg[seg])), float(r[seg].min()), int(hi - lo + 1)


def judge_orientation(obj_angle_deg, expect_deg, tol_deg=15.0):
    """박스를 expect_deg 방향(정면 0, 왼쪽 +)에 두었을 때 측정 각도로 설정 문제를 진단한다.

    Returns:
        (ok, 메시지). ok 가 아니면 scan_filter 의 flip / yaw_offset_deg 를 어떻게 고칠지 적는다.
    """
    if not np.isfinite(obj_angle_deg):
        return False, '물체를 못 찾음: 박스를 2 m 안, ±150° 안에 두고 주변을 비운다'

    def diff(a, b):
        return (a - b + 180.0) % 360.0 - 180.0

    if abs(diff(obj_angle_deg, expect_deg)) <= tol_deg:
        return True, f'방향 정상 (측정 {obj_angle_deg:+.1f}°, 기대 {expect_deg:+.1f}°)'
    if abs(diff(-obj_angle_deg, expect_deg)) <= tol_deg:
        return False, f'좌우가 뒤집힘 (측정 {obj_angle_deg:+.1f}°): scan_filter.flip 을 바꾼다'
    off = diff(expect_deg, obj_angle_deg)
    return False, (f'각도가 {off:+.1f}° 어긋남 (측정 {obj_angle_deg:+.1f}°): '
                   f'scan_filter.yaw_offset_deg 를 약 {off:+.0f} 로. 케이블이 차 뒤를 향하는지도 본다')


# ── 정지 잡음 시험 ────────────────────────────────────────────────────────
def noise_stats(stack, fov_deg=FOV_DEG, angles=None, min_valid=0.8):
    """차를 세워 두고 모은 스캔 (T, N) → 빔별 표준편차 통계.

    프레임의 min_valid 이상에서 유효했던 빔만 쓴다.
    Returns:
        dict(median_std, p95_std, within_spec (std ≤ 3 cm 비율), dropout (무효 비율), beams_used)
    """
    s = np.asarray(stack, dtype=float)
    ok = valid_mask(s)
    use = ok.mean(axis=0) >= min_valid
    if angles is not None:
        use &= np.abs(np.degrees(np.asarray(angles, dtype=float))) <= fov_deg / 2
    if not use.any():
        return dict(median_std=float('nan'), p95_std=float('nan'), within_spec=0.0,
                    dropout=float(1 - ok.mean()), beams_used=0)
    masked = np.where(ok, s, np.nan)[:, use]
    std = np.nanstd(masked, axis=0)
    return dict(median_std=float(np.median(std)), p95_std=float(np.percentile(std, 95)),
                within_spec=float(np.mean(std <= ACCURACY)), dropout=float(1 - ok[:, use].mean()),
                beams_used=int(use.sum()))


# ── 종합 판정 ─────────────────────────────────────────────────────────────
def check_items(summary, hz=None, freq_hz=20.0, frame_id=None, expect_frame=None):
    """요약값을 사양과 비교해 [(항목, ok, 메시지)] 를 만든다."""
    items = []
    if hz is not None:
        ok = np.isfinite(hz) and abs(hz - freq_hz) <= 0.1 * freq_hz
        items.append(('주기', ok, f'{hz:.1f} Hz (설정 {freq_hz:.0f} Hz)'))
    res = expected_resolution_deg(freq_hz)
    ok = np.isfinite(summary.resolution_deg) and abs(summary.resolution_deg - res) <= 0.25 * res
    items.append(('분해능', ok, f'{summary.resolution_deg:.3f}° (기대 {res:.2f}°)'))
    lo, hi = summary.span_deg
    ok = np.isfinite(lo) and lo <= -140.0 and hi >= 140.0
    items.append(('유효 각도', ok, f'{lo:+.0f}° ~ {hi:+.0f}° (기대 약 ±150°. 한쪽만 짧으면 tea.yaml sample_rate 25)'))
    items.append(('유효 비율', summary.valid_ratio >= 0.7,
                  f'{summary.valid_ratio:.0%} (±150° 안. 실내에서 70% 미만이면 반사·가림 확인)'))
    if expect_frame is not None:
        items.append(('frame_id', frame_id == expect_frame, f'{frame_id} (기대 {expect_frame})'))
    return items
