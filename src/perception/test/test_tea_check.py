"""tea_check 계산 함수 테스트 (ROS 없이, 가짜 스캔으로)."""
import numpy as np
import pytest

from perception.core import tea_check as tc

FREQ = 20.0


def fake_scan(box=None, room=3.0, noise=0.0, seed=0, fov=300.0):
    """반지름 room 의 원형 방 + (각도 °, 거리 m, 폭 m) 박스 하나. TEA 와 같은 0.24° 간격."""
    res = np.radians(tc.expected_resolution_deg(FREQ))
    angles = np.arange(-np.pi, np.pi, res)
    r = np.full(angles.size, room)
    if box is not None:
        ang, dist, width = box
        half = np.arctan2(width / 2, dist)
        d = (angles - np.radians(ang) + np.pi) % (2 * np.pi) - np.pi
        r[np.abs(d) <= half] = dist
    r[np.abs(np.degrees(angles)) > fov / 2] = 0.0      # 사각: 드라이버는 0 을 낸다
    if noise:
        r = r + np.random.default_rng(seed).normal(0, noise, r.size) * (r > 0)
    return r, angles


def test_spec_numbers():
    assert tc.expected_resolution_deg(20) == pytest.approx(0.24)
    assert tc.expected_points(20) == pytest.approx(1250)


def test_summary_of_clean_scan():
    r, a = fake_scan()
    s = tc.summarize(r, a)
    assert s.resolution_deg == pytest.approx(0.24, abs=1e-6)
    assert s.span_deg[0] == pytest.approx(-150, abs=0.5)
    assert s.span_deg[1] == pytest.approx(150, abs=0.5)
    assert s.valid_ratio > 0.99
    assert s.sectors['front'] == pytest.approx(3.0)
    assert all(ok for _, ok, _ in tc.check_items(s, hz=20.0))


def test_short_span_is_flagged():
    r, a = fake_scan(fov=240.0)  # 드라이버가 스캔 끝을 자른 경우
    items = dict((k, ok) for k, ok, _ in tc.check_items(tc.summarize(r, a), hz=20.0))
    assert items['유효 각도'] is False


def test_rate_stats_counts_missed_frames():
    t = np.arange(0, 2.0, 0.05)
    t = np.delete(t, [10, 20])  # 두 프레임 빠짐
    hz, gap, missed = tc.rate_stats(t)
    assert missed == 2
    assert gap == pytest.approx(0.1)


@pytest.mark.parametrize('ang', [45.0, -45.0, 0.0, 120.0])
def test_nearest_object_finds_box(ang):
    r, a = fake_scan(box=(ang, 0.8, 0.3))
    deg, dist, n = tc.nearest_object(r, a)
    assert deg == pytest.approx(ang, abs=1.0)
    assert dist == pytest.approx(0.8)
    assert n > 5


def test_orientation_ok_flip_and_offset():
    assert tc.judge_orientation(44.0, 45.0)[0]
    ok, msg = tc.judge_orientation(-45.0, 45.0)
    assert not ok and 'flip' in msg
    ok, msg = tc.judge_orientation(-45.0 + 180.0, 45.0)   # 180° 돌아간 장착
    assert not ok and 'yaw_offset_deg' in msg
    assert not tc.judge_orientation(float('nan'), 45.0)[0]


def test_noise_stats_within_spec():
    stack = np.stack([fake_scan(noise=0.01, seed=s)[0] for s in range(40)])
    _, a = fake_scan()
    n = tc.noise_stats(stack, angles=a)
    assert n['median_std'] == pytest.approx(0.01, abs=0.003)
    assert n['within_spec'] > 0.99
    assert n['beams_used'] == pytest.approx(1250, abs=2)


def test_noise_stats_large_noise_fails_spec():
    stack = np.stack([fake_scan(noise=0.06, seed=s)[0] for s in range(40)])
    assert tc.noise_stats(stack)['within_spec'] < 0.2
