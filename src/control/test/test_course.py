"""코스 기억(core/course.py) 테스트."""
import numpy as np
import pytest

from control.core.course import (
    CourseParams, corridor_pose, course_from_legs, course_goal, course_reset, course_step)

LEGS = [[6.5, 90, 1.05], [8.0, 90, 1.2], [6.5, 0, 1.2]]
P = CourseParams()
P_LEARN = CourseParams(learn_scale=0.5)


def drive(state, course, ds_list, dyaw_list, scale=1.0, p=P):
    for ds, dy in zip(ds_list, dyaw_list):
        state = course_step(state, course, ds * scale, dy, p=p)
    return state


def test_legs_make_polyline():
    c = course_from_legs(LEGS)
    assert c.points[1] == pytest.approx([6.5, 0.0])
    assert c.points[2] == pytest.approx([6.5, 8.0])
    assert c.length == pytest.approx(21.0)


def test_goal_straight_ahead_on_first_leg():
    c = course_from_legs(LEGS)
    g = course_goal(course_reset(c), c, P)
    assert g == pytest.approx([P.look, 0.0])


def test_goal_turns_left_before_left_corner():
    c = course_from_legs(LEGS)
    s = drive(course_reset(c), c, [0.05] * 100, [0.0] * 100)   # 5 m 감
    g = course_goal(s, c, P)
    assert g[1] > 0.5  # 코너 1.5 m 앞: goal 이 왼쪽으로 꺾인 다음 통로 쪽


@pytest.mark.parametrize('scale', [0.85, 1.15])
def test_corner_resyncs_odom_scale_error(scale):
    # odom 거리가 15 % 틀려도, 실제로 90° 꺾으면 코너 위치로 다시 맞는다.
    c = course_from_legs(LEGS)
    ds = [0.05] * 130                       # 실제 6.5 m 직진
    turn = [np.radians(90) / 20] * 20        # 그 뒤 실제로 왼쪽 90° (짧은 호)
    s = drive(course_reset(c), c, ds + [0.05] * 20, [0.0] * 130 + turn, scale, P_LEARN)
    assert s.k == 2                          # 첫 코너를 지났다
    assert s.s == pytest.approx(6.5 + 1.0 * scale, abs=0.6)
    assert s.scale == pytest.approx(1.0 + 0.5 * (scale - 1.0), abs=0.05)   # 배율을 절반만큼 배웠다
    assert abs(s.psi) < np.radians(10)


def test_waits_at_corner_until_it_actually_turns():
    c = course_from_legs(LEGS)
    s = drive(course_reset(c), c, [0.05] * 160, [0.0] * 160)  # 8 m 직진, 꺾지 않음
    assert s.k == 1 and s.s <= 6.5 + P.snap_hold + 1e-9


def test_inactive_after_end_and_before_reset():
    c = course_from_legs(LEGS)
    from control.core.course import CourseState
    assert course_goal(CourseState(), c, P) is None


def test_corridor_pose_in_tilted_corridor():
    from perception.core.synth import beam_angles, corridor, raycast, to_car_frame
    a = beam_angles()
    # 후륜축이 통로 가운데에서 왼쪽 0.1 m, 통로에 대해 왼쪽으로 10° 돌아 있다
    yaw = np.radians(10)
    lx, ly = 0.27 * np.cos(yaw), 0.1 + 0.27 * np.sin(yaw)
    r = raycast(a, to_car_frame(corridor(1.1), x=lx, y=ly, yaw_deg=10))
    lateral, width, psi = corridor_pose(r, a, 0.27)
    assert lateral == pytest.approx(0.1, abs=0.02)
    assert width == pytest.approx(1.1, abs=0.02)
    assert np.degrees(psi) == pytest.approx(10, abs=1.0)


def test_corner_opening_finds_inner_wall_end():
    # 오른쪽 벽이 x = 1.0 (후륜축 기준) 에서 끝나고 오른쪽으로 통로가 열린다
    from control.core.course import corner_opening
    from perception.core.synth import beam_angles, raycast
    a = beam_angles()
    lx = 0.27
    walls = np.array([[-5, 0.55, 5, 0.55],            # 왼쪽 벽 (계속)
                      [-5, -0.55, 1.0, -0.55],        # 오른쪽 벽, x = 1.0 에서 끝
                      [1.0, -0.55, 1.0, -5.0],        # 오른쪽으로 열린 통로의 가까운 벽
                      [2.2, 0.55, 2.2, -5.0]])        # 앞 벽 (통로 바깥)
    r = raycast(a, walls - np.array([lx, 0, lx, 0]))
    x_open = corner_opening(r, a, lx, -1.0, 0.55)
    assert x_open == pytest.approx(1.0, abs=0.15)
    assert corner_opening(r, a, lx, 1.0, 0.55) is None   # 왼쪽은 안 열렸다


def test_corner_fix_pulls_s_toward_measured_corner():
    from control.core.course import CourseState, course_corner_fix
    from perception.core.synth import beam_angles, raycast
    c = course_from_legs([[6.5, -90, 1.1], [5.0, 0, 1.1]])   # 6.5 m 뒤 오른쪽 90°
    a = beam_angles()
    lx = 0.27
    # 참 위치: 코너 중심 1.6 m 앞 (s = 4.9). 안쪽(오른쪽) 벽은 코너 중심 0.55 m 앞에서 끝난다 → x_open ≈ 1.05
    walls = np.array([[-5, 0.55, 5, 0.55], [-5, -0.55, 1.05, -0.55], [1.05, -0.55, 1.05, -5.0],
                      [2.15, 0.55, 2.15, -5.0]])
    r = raycast(a, walls - np.array([lx, 0, lx, 0]))
    wrong = CourseState(True, 4.3, 0.0, 0.0, 1)           # odom 이 0.6 m 덜 왔다고 한다
    import dataclasses
    fixed = course_corner_fix(wrong, c, r, a, lx, dataclasses.replace(P, fix_gain=1.0))
    assert fixed.s == pytest.approx(4.9, abs=0.15)
