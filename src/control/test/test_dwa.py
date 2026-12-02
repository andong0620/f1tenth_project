"""DWA(core/dwa.py) 테스트. 가짜 스캔(perception.core.synth)으로 상황을 만든다.

스캔은 LiDAR 기준이라, 후륜축이 원점이 되도록 세계를 x = -lidar_x 만큼 옮겨 만든다.
"""
import numpy as np
import pytest

from control.core.dwa import (
    DwaParams, arc, carry_points, follow_dwa, plan_dwa, scan_points, select, steer_candidates,
    steer_to_kappa)
from perception.core.synth import beam_angles, box, corridor, raycast, to_car_frame

P = DwaParams()
ANGLES = beam_angles()


def scan(segments, y=0.0, yaw_deg=0.0):
    """후륜축이 (0, y) 에서 yaw_deg 로 서 있을 때의 LiDAR 스캔."""
    yaw = np.radians(yaw_deg)
    lx, ly = P.lidar_x * np.cos(yaw), y + P.lidar_x * np.sin(yaw)
    return raycast(ANGLES, to_car_frame(segments, x=lx, y=ly, yaw_deg=yaw_deg))


class TestGeometry:

    def test_candidates_are_asymmetric_and_include_straight(self):
        s = np.degrees(steer_candidates(15, P))
        assert s.min() == pytest.approx(-13.0)
        assert s.max() == pytest.approx(20.0)
        assert np.any(np.isclose(s, 0.0))

    def test_arc_radius_matches_bicycle_model(self):
        k = steer_to_kappa(np.radians(13.0), P.wheelbase)
        assert 1.0 / k == pytest.approx(1.40, abs=0.01)  # 오른쪽 최대 조향의 회전 반경
        quarter = arc(0.0, 0.0, 0.0, k, np.pi / 2 / k, 0.01)[-1]
        assert quarter[0] == pytest.approx(1.0 / k, abs=1e-6)
        assert quarter[1] == pytest.approx(1.0 / k, abs=1e-6)

    def test_carry_points_inverts_motion(self):
        pts = np.array([[1.0, 0.5], [2.0, -0.3]])
        moved = carry_points(pts, 0.2, 0.1, np.radians(10))
        c, s = np.cos(np.radians(10)), np.sin(np.radians(10))
        back = np.stack([c * moved[:, 0] - s * moved[:, 1], s * moved[:, 0] + c * moved[:, 1]], 1) + [0.2, 0.1]
        assert back == pytest.approx(pts)

    def test_invalid_beams_become_far_points(self):
        r = np.full(ANGLES.size, np.nan)
        pts = scan_points(r, ANGLES, P)
        assert len(pts) > 0
        d = np.hypot(pts[:, 0] - P.lidar_x, pts[:, 1])
        assert d == pytest.approx(np.full(len(pts), P.unknown_range), abs=P.voxel)


class TestSelect:

    def test_straight_corridor_goes_straight(self):
        r = select(scan(corridor(1.1)), ANGLES, P)
        assert r.valid
        assert abs(np.degrees(r.steer)) <= 3.0

    @pytest.mark.parametrize('y, sign', [(0.2, -1), (-0.2, 1)])
    def test_off_center_steers_back(self, y, sign):
        r = select(scan(corridor(1.1), y=y), ANGLES, P)
        assert np.sign(r.steer) == sign

    def test_dark_duct_front_dropout_does_not_stop(self):
        # 1201_2018: 검은 덕트에서 1.2 m 밖 빔이 거의 안 돌아왔다. 빈 빔 때문에 멈추면 안 된다.
        r = scan(corridor(1.1))
        r[r > 1.2] = np.nan
        assert select(r, ANGLES, P).valid

    def test_wall_right_ahead_is_invalid(self):
        # 차 앞끝(후륜축 +0.44 m)에서 0.16 m 앞 벽. 지연 동안 0.175 m 를 가므로 어느 원호도 min_free 를 못 넘는다.
        wall = np.vstack([corridor(1.1), [[0.6, -1.0, 0.6, 1.0]]])
        valid, xs, ys, _ = plan_dwa(scan(wall), ANGLES, P)
        assert not valid and xs.size == 0

    def test_box_in_lane_is_avoided(self):
        world = np.vstack([corridor(1.4), box(1.3, 0.15, 0.3, 0.3)])
        r = select(scan(world), ANGLES, P)
        assert r.valid and r.steer < 0.0  # 박스가 왼쪽에 걸쳐 있다 → 오른쪽으로

    def test_goal_pulls_toward_its_side(self):
        # 앞이 넓게 트인 곳: 점수는 거의 같고, goal 이 방향을 정한다.
        open_area = np.array([[-1.0, 3.0, 5.0, 3.0], [-1.0, -3.0, 5.0, -3.0]])
        right = select(scan(open_area), ANGLES, P, goal=(1.5, -1.5)).steer
        left = select(scan(open_area), ANGLES, P, goal=(1.5, 1.5)).steer
        assert right < 0.0 < left


class TestOutput:

    def test_target_point_reproduces_steer_with_pure_pursuit(self):
        r = select(scan(corridor(1.1), y=0.2), ANGLES, P)
        x, y = r.target
        kappa = 2.0 * y / (x * x + y * y)  # pure pursuit (팀 control/core/tracking.py 와 같은 식)
        assert np.arctan(P.wheelbase * kappa) == pytest.approx(r.steer, abs=1e-6)

    def test_follow_dwa_stops_when_blocked(self):
        wall = np.vstack([corridor(1.1), [[0.6, -1.0, 0.6, 1.0]]])
        steer, speed = follow_dwa(scan(wall), ANGLES, P, prev_steer=0.1)
        assert speed == 0.0 and steer == pytest.approx(0.1)

    def test_speed_within_limits(self):
        _, speed = follow_dwa(scan(corridor(1.1)), ANGLES, P)
        assert P.min_speed <= speed <= P.max_speed
