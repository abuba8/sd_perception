"""Unit tests of the control building blocks."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from control.config import ControlConfig
from control.controller import DrivingController
from control.lane_memory import LaneMemory, shift_lane
from control.lateral import LateralController, pure_pursuit_curvature
from control.longitudinal import PedalMapper, SpeedController, idm_accel, stop_accel
from control.obstacles import ObstacleTracker, PositionVelocityFilter
from control.odometry import Motion, Odometry
from control.road_rules import (LightDecision, SpeedLimitRule, StopSignRule, StopSignState,
                                TrafficLightRule)
from perception.types import (CLASS_CAR, CLASS_TRUCK, Detection, EgoLane, EgoState, ScenePerception, Track,
                              TrafficLight, TrafficSign)

CFG = ControlConfig()
STRAIGHT = EgoLane((0.0, 0.0, 0.0), 3.5, 0.9)


def arc_lane(curvature: float) -> EgoLane:
    """Lane seen from the camera when the rear axle drives exactly on an arc."""
    a = CFG.camera_to_rear_axle_m
    return EgoLane((curvature * a * a / 2, curvature * a, curvature / 2), 3.5, 0.9)


# --- odometry and lane memory ------------------------------------------------ #

def test_odometry_drives_a_quarter_circle():
    odo = Odometry(camera_to_rear_axle_m=0.0)
    radius, speed, dt = 20.0, 5.0, 0.05
    steps = round(math.pi / 2 * radius / speed / dt)
    for i in range(steps + 1):
        odo.update(i * dt, dt, speed, 1.0 / radius)
    whole = odo.since(-1.0)                    # clamped to the oldest pose kept
    assert whole.dpsi == pytest.approx(odo.HISTORY_S * speed / radius, rel=0.03)
    assert odo.s == pytest.approx(steps * speed * dt)


def test_odometry_accounts_for_the_camera_lever_arm():
    odo = Odometry(camera_to_rear_axle_m=1.5)
    odo.update(0.0, 0.1, 5.0, 0.1)
    odo.update(0.1, 0.1, 5.0, 0.1)             # turns left by 0.05 rad
    assert odo.since(0.0).dy == pytest.approx(0.5 * 0.025 + 1.5 * math.sin(0.05), abs=1e-3)


def test_shift_lane_matches_exact_geometry():
    lane = EgoLane((0.5, 0.05, 0.004), 3.5, 0.9)
    motion = Motion(dx=2.0, dy=0.1, dpsi=0.03)
    moved = shift_lane(lane, motion)
    # A lane point 10 m ahead, transformed rigidly, must lie on the shifted lane.
    px, py = 10.0 - motion.dx, lane.y_at(10.0) - motion.dy
    x = math.cos(motion.dpsi) * px + math.sin(motion.dpsi) * py
    y = -math.sin(motion.dpsi) * px + math.cos(motion.dpsi) * py
    assert moved.y_at(x) == pytest.approx(y, abs=0.03)
    assert moved.x_max_m == lane.x_max_m - 2.0


def test_lane_memory_rejects_a_jump_unless_it_persists():
    memory = LaneMemory(CFG)
    memory.correct(STRAIGHT, Motion(), 0.1)
    neighbour = EgoLane((3.5, 0.0, 0.0), 3.5, 0.9)
    memory.predict(Motion(), 0.1)
    memory.correct(neighbour, Motion(), 0.1)
    assert abs(memory.lane.coeffs[0]) < 0.01
    for _ in range(6):
        memory.predict(Motion(), 0.1)
        memory.correct(neighbour, Motion(), 0.1)
    assert memory.lane.coeffs[0] == pytest.approx(3.5)


@pytest.mark.parametrize("bad", [
    None,
    EgoLane((0, 0, 0), 3.5, 0.1),                       # low confidence
    EgoLane((0, 0, 0), 9.0, 0.9),                       # absurd width
    EgoLane((0, 0, 0), 3.5, 0.9, source="memory"),      # not a measurement
    EgoLane((float("nan"), 0, 0), 3.5, 0.9),
])
def test_unusable_lanes_leave_the_car_blind(bad):
    memory = LaneMemory(CFG)
    memory.predict(Motion(), 0.1)
    memory.correct(bad, Motion(), 0.1)
    assert memory.lane is None and memory.blind_s > 0


# --- steering ---------------------------------------------------------------- #

@pytest.mark.parametrize("curvature", [0.0, 0.02, -0.04])
def test_pure_pursuit_reproduces_the_curvature_of_an_arc(curvature):
    kappa = pure_pursuit_curvature(arc_lane(curvature), 8.0, -CFG.camera_to_rear_axle_m)
    assert kappa == pytest.approx(curvature, rel=0.05, abs=1e-6)


@pytest.mark.parametrize("method", ["pure_pursuit", "stanley"])
def test_steers_towards_a_lane_on_the_left(method):
    lateral = LateralController(ControlConfig(lateral_method=method))
    assert lateral.step(EgoLane((0.5, 0.0, 0.0), 3.5, 0.9), 8.0, 0.1) > 0


def test_steering_is_rate_limited_and_bounded_by_lateral_acceleration():
    lateral = LateralController(CFG)
    speed, previous = 15.0, 0.0
    for _ in range(50):
        steer = lateral.step(EgoLane((6.0, 0.8, 0.0), 3.5, 0.9), speed, 0.1)
        assert abs(steer - previous) * CFG.max_wheel_angle_rad <= CFG.steer_rate_rad_s * 0.1 + 1e-9
        previous = steer
    assert speed ** 2 * abs(lateral.path_curvature) <= CFG.max_steer_lat_accel_mps2 * 1.001


def test_unknown_lateral_method_is_an_error():
    with pytest.raises(ValueError):
        LateralController(ControlConfig(lateral_method="magic"))


# --- speed ------------------------------------------------------------------- #

def test_speed_controller_removes_the_error_left_by_drag():
    pi, speed, dt = SpeedController(CFG), 5.0, 0.1
    for _ in range(600):
        accel = pi.step(10.0, speed)
        pi.learn(10.0, speed, dt)
        speed += (accel - 0.05 * speed) * dt
    assert speed == pytest.approx(10.0, abs=0.1)


def test_integral_does_not_wind_up_when_saturated():
    pi = SpeedController(CFG)
    for _ in range(1000):
        pi.learn(15.0, 0.0, 0.1)
    assert pi.step(15.0, 15.0) == pytest.approx(0.0)


def test_pedals_are_exclusive_and_emergency_skips_the_jerk_limit():
    pedals = PedalMapper(CFG)
    for accel in (2.0, -1.0, 3.0, -8.0, 0.5):
        throttle, brake = pedals.step(accel, 0.1)
        assert throttle * brake == 0.0 and 0 <= throttle <= 1 and 0 <= brake <= 1
    assert pedals.step(-8.0, 0.1, emergency=True) == (0.0, 1.0)


def test_stop_profile_stops_at_the_line():
    speed, position, hardest = 12.0, 0.0, 0.0
    for _ in range(3000):
        accel = max(-8.0, min(1.0, stop_accel(speed, 50.0 - position, 2.0)))
        hardest = min(hardest, accel)
        speed = max(0.0, speed + accel * 0.02)
        position += speed * 0.02
    assert position == pytest.approx(50.0, abs=0.5)
    assert hardest > -3.0


def test_idm_brakes_when_closing_and_accepts_a_matched_gap():
    assert idm_accel(10.0, math.inf, 15.0, 0.0, CFG) < -4.0
    comfortable = CFG.idm_min_gap_m + 10.0 * CFG.idm_time_headway_s
    assert idm_accel(10.0, math.inf, comfortable, 10.0, CFG) == pytest.approx(0.0, abs=1e-6)


def test_kalman_filter_finds_the_velocity():
    f = PositionVelocityFilter(0.0, 1.0, 0.0, 5.0)
    for i in range(1, 41):
        f.predict(0.1, 1.0)
        f.update(3.0 * i * 0.1, 0.5)
    assert f.v == pytest.approx(3.0, abs=0.2)


# --- signs and lights -------------------------------------------------------- #

BOX = (330, 200, 340, 210)      # nearly straight ahead


def stop(distance: float) -> TrafficSign:
    return TrafficSign("stop", "Stop", 0.8, BOX, distance_m=distance)


def test_stop_sign_is_obeyed_once_even_if_it_stays_in_view():
    rule, s = StopSignRule(CFG), 0.0
    for _ in range(3):
        rule.observe([stop(20.0 - s)], s, 640, None)
        rule.advance(s, 5.0, 0.1)
    assert rule.state is StopSignState.APPROACHING
    s = 14.0                                    # out of view from here on
    rule.advance(s, 0.0, 0.1)
    assert rule.state is StopSignState.WAITING
    for _ in range(21):
        rule.advance(s, 0.0, 0.1)
    assert rule.state is StopSignState.CLEAR
    for _ in range(5):                          # pulling away, sign still visible
        rule.observe([stop(3.0)], s, 640, None)
        rule.advance(s, 1.0, 0.1)
    assert rule.state is StopSignState.CLEAR


def test_a_single_false_stop_sign_is_ignored():
    rule = StopSignRule(CFG)
    rule.observe([stop(20.0)], 0.0, 640, None)
    for _ in range(30):
        rule.advance(0.0, 10.0, 0.1)
    rule.observe([stop(20.0)], 0.0, 640, None)
    rule.advance(0.0, 10.0, 0.1)
    assert rule.state is StopSignState.CLEAR


def show(rule: TrafficLightRule, state: str, distance: float, speed: float, frames: int = 4) -> None:
    for _ in range(frames):
        rule.observe([TrafficLight(state, 0.7, BOX, distance)], 0.0, 640, None)
        rule.advance(0.0, speed, 0.1)


def test_red_stops_and_only_green_releases():
    rule = TrafficLightRule(CFG)
    show(rule, "red", 40.0, 10.0)
    assert rule.decision is LightDecision.STOP
    for _ in range(50):                         # out of sight, still moving
        rule.advance(0.0, 5.0, 0.1)
    assert rule.decision is LightDecision.STOP
    show(rule, "green", 40.0, 0.0, frames=8)
    assert rule.decision is LightDecision.NONE


def test_yellow_too_close_to_stop_is_driven_through():
    rule = TrafficLightRule(CFG)
    show(rule, "yellow", 14.0, 12.0)
    assert rule.decision is LightDecision.NONE
    rule = TrafficLightRule(CFG)
    show(rule, "yellow", 45.0, 12.0)
    assert rule.decision is LightDecision.STOP


def test_one_misread_frame_does_not_change_the_light():
    rule = TrafficLightRule(CFG)
    show(rule, "red", 40.0, 8.0, frames=8)
    show(rule, "green", 40.0, 8.0, frames=1)
    assert rule.decision is LightDecision.STOP


def test_speed_limit_is_voted_and_applied_at_the_sign():
    rule = SpeedLimitRule(CFG)
    for value in (30, 80, 30, 30, 30):
        rule.observe([TrafficSign("speed_limit", "", 0.7, BOX, value, 15.0)], 0.0, 640, None)
        rule.advance(0.0, 0.1)
    assert rule.limit_kmh == 50.0
    assert 30 / 3.6 < rule.allowed_speed(0.0) < 50 / 3.6      # easing down already
    rule.advance(21.0, 0.1)
    assert rule.limit_kmh == 30.0


# --- controller -------------------------------------------------------------- #

def scene(t: float, **kwargs) -> ScenePerception:
    return ScenePerception(640, 480, timestamp_s=t, **kwargs)


def test_without_any_lane_the_car_brakes_and_keeps_the_wheel_still():
    command = DrivingController().step(scene(0.0), EgoState(8.0, 0.0))
    assert command.mode == "lost" and command.throttle == 0.0 and command.steer == 0.0


def test_stale_images_count_as_blindness():
    controller = DrivingController()
    modes = [controller.step(scene(0.0, ego_lane=STRAIGHT), EgoState(8.0, i * 0.1)).mode
             for i in range(60)]
    assert modes[1] == "cruise" and modes[-1] == "lost"


def test_a_detection_seen_once_does_not_cause_braking():
    controller = DrivingController()
    ghost = Track(1, Detection(0, CLASS_CAR, 0.9, BOX), distance_m=14.0, lateral_m=0.0)
    for i in range(30):
        tracks = [ghost] if i == 15 else []
        command = controller.step(scene(i * 0.1, ego_lane=STRAIGHT, tracks=tracks),
                                  EgoState(8.0, i * 0.1))
        assert command.mode == "cruise" and command.brake == 0.0


def test_a_car_in_the_next_lane_of_a_curve_is_not_a_lead():
    """Judged straight ahead it would be in our way; judged along the lane it is not."""
    controller = DrivingController()
    lane = arc_lane(1 / 60)
    d = 22.0
    oncoming_offset = 3.5
    car = Track(1, Detection(0, CLASS_CAR, 0.9, BOX), distance_m=d,
                lateral_m=lane.y_at(d) - oncoming_offset)
    assert abs(car.lateral_m) < 1.6
    for i in range(20):
        command = controller.step(scene(i * 0.1, ego_lane=lane, tracks=[car]), EgoState(0.0, i * 0.1))
    assert command.mode == "cruise"


def test_a_passing_car_cut_off_by_the_picture_does_not_swerve_into_our_lane():
    """Its visible part ends at 1.7 m left of us; the car's middle is at 2.6 m or more."""
    tracker = ObstacleTracker(CFG)
    distance, inner_edge_m = 5.0, 1.7
    x2 = int(320 - 502.3 * inner_edge_m / distance)
    visible_middle_m = distance * (320 - x2 / 2) / 502.3
    car = Track(1, Detection(0, CLASS_CAR, 0.9, (0, 150, x2, 330)), distance_m=distance,
                lateral_m=visible_middle_m)
    tracker.update([car], STRAIGHT, 0.0, 5.0, 640)
    assert tracker.obstacles[0].across.x == pytest.approx(inner_edge_m + 0.9, abs=0.05)


def test_long_bus_leaving_the_picture_does_not_swerve_into_our_lane():
    """Recorded drive (town, seed 11): an oncoming bus passes in the next lane.

    When its front leaves the picture, the edge we still see is the bus's far
    end. The car took that for the near end moving over, and braked fully.
    """
    tracker = ObstacleTracker(CFG)
    lane = EgoLane((0.0, 0.0, 0.0), 3.4, 1.0)
    recorded = [  # time, own speed, distance, lateral, box
        (57.0, 2.8, 22.0, 3.4, (205, 180, 275, 268)), (57.3, 3.2, 20.0, 3.4, (190, 178, 274, 270)),
        (57.6, 3.7, 18.0, 3.4, (175, 174, 273, 273)), (57.9, 4.1, 15.8, 3.4, (150, 168, 272, 278)),
        (58.2, 4.5, 13.6, 3.45, (117, 157, 270, 284)), (58.5, 5.0, 11.9, 3.60, (69, 141, 268, 291)),
        (58.8, 5.5, 9.2, 3.51, (5, 116, 259, 306)), (59.1, 5.9, 5.9, 2.90, (-15, 62, 250, 340)),
        (59.4, 6.4, 3.9, 2.06, (-8, 4, 232, 388)), (59.7, 6.4, 2.7, 1.95, (1, -4, 201, 372))]
    odometer = 0.0
    for t, speed, distance, lateral, box in recorded:
        track = Track(27, Detection(1, CLASS_TRUCK, 0.9, box), hits=9,
                      distance_m=distance, lateral_m=lateral)
        tracker.predict(0.3)
        odometer += 0.3 * speed
        tracker.update([track], lane, odometer, speed, 640)
        tracker.refresh_corridor(odometer, 0.3)
        assert not any(o.in_corridor for o in tracker.obstacles), f"braked at {t} s"


def test_oncoming_car_in_a_bend_causes_no_emergency_brake():
    """Recorded in the game ("curves", t = 33.9 s, vision). Distances to the far
    car were a little long, so in the bend it seemed to drift towards our lane, and
    the last box lagged behind the passing car. Extrapolating the drift made the
    controller brake fully for a car that passed 3.5 m to our left. Vehicles are
    now assumed to keep their lane, and an oncoming one must stay in ours for a
    moment before it counts.
    """
    lane = EgoLane((-0.07, 0.037, 0.006), 3.5, 0.8, x_max_m=38.0)
    seen = [(39, 16.4), (31, 13.2), (25, 9.4), (18, 6.3), (10, 4.0), (5, 1.9)]
    controller = DrivingController()
    for i in range(21):                         # images every 0.3 s, control every 0.1 s
        k = i // 3
        t = 0.3 * k
        kind = CLASS_CAR if k < 2 else CLASS_TRUCK
        car = [Track(1, Detection(0, kind, 0.9, BOX), distance_m=float(seen[k][0]),
                     lateral_m=seen[k][1])] if k < len(seen) else []
        command = controller.step(scene(t, ego_lane=lane, tracks=car), EgoState(12.4, 0.1 * i))
        assert command.mode == "cruise"


def test_a_real_head_on_course_does_cause_an_emergency_brake():
    controller, modes = DrivingController(), []
    for i in range(20):
        t = 0.1 * i
        car = Track(1, Detection(0, CLASS_CAR, 0.9, BOX), distance_m=50.0 - 24.0 * t, lateral_m=0.0)
        command = controller.step(scene(t, ego_lane=STRAIGHT, tracks=[car]), EgoState(12.0, t))
        modes.append(command.mode)
    assert "emergency" in modes


def test_a_repeated_sighting_counts_once():
    """The pipeline repeats its last signs on frames where the sign networks rest."""
    controller = DrivingController()
    seen_once = replace(stop(30.0), seen_at_s=0.0)
    limit = TrafficSign("speed_limit", "", 0.9, BOX, 30, 10.0, seen_at_s=0.0)
    for i in range(10):
        command = controller.step(scene(0.1 * i, ego_lane=STRAIGHT, signs=[seen_once, limit]),
                                  EgoState(8.0, 0.1 * i))
    assert command.mode != "stopping" or "stop sign?" in command.reason
    assert controller.speed_limit_kmh == 50.0


def test_an_old_sighting_is_placed_where_the_car_was_then():
    controller, distances = DrivingController(), {}
    for i in range(12):
        looked = 0.4 * (i // 4)                 # a look every 0.4 s, repeated in between
        sign = replace(stop(40.0 - 10.0 * looked), seen_at_s=looked)
        controller.step(scene(0.1 * i, ego_lane=STRAIGHT, signs=[sign]), EgoState(10.0, 0.1 * i))
    assert controller.stop_sign_distance_m == pytest.approx(40.0 - 11.0, abs=0.6)


def test_near_readings_overrule_consistent_far_misreadings():
    """Recorded in the game: a 30 sign, read as 50 six times until 19 m away. Far
    readings are all wrong in the same way, so their number proves little."""
    rule, s = SpeedLimitRule(CFG), 0.0
    readings = [(50, 34.2), (50, 31.4), (50, 25.1), (50, 22.2), (50, 20.9), (50, 18.8),
                (30, 13.0), (30, 10.5), (30, 7.7)]
    for (value, distance), following in zip(readings, [*readings[1:], (0, 5.0)]):
        rule.observe([TrafficSign("speed_limit", "", 0.75, BOX, value, distance)], s, 640, None)
        rule.advance(s, 0.3)
        s += distance - following[1]
    assert rule.allowed_speed(s) < 40 / 3.6          # known before the sign is passed
    rule.advance(s + 6.0, 0.3)
    assert rule.limit_kmh == 30.0


def test_two_limit_signs_close_together_stay_apart():
    rule = SpeedLimitRule(CFG)
    for s in range(0, 45):                      # signs at 20 m (30 km/h) and 40 m (70 km/h)
        signs = [TrafficSign("speed_limit", "", 0.9, BOX, value, at - s)
                 for value, at in ((30, 20.0), (70, 40.0)) if at - s > 4.0]
        rule.observe(signs, float(s), 640, None)
        rule.advance(float(s), 0.1)
        if s == 30:
            assert rule.limit_kmh == 30.0
    assert rule.limit_kmh == 70.0


def test_reset_forgets_everything():
    controller = DrivingController()
    for i in range(5):
        controller.step(scene(i * 0.1, ego_lane=STRAIGHT, signs=[stop(15.0)]), EgoState(5.0, i * 0.1))
    controller.reset()
    assert controller.lane is None
    assert controller.step(scene(0.0, ego_lane=STRAIGHT), EgoState(5.0, 0.0)).mode == "cruise"


def test_sharp_close_reading_beats_many_blurred_distant_ones():
    """From a recorded drive: a 30 sign was misread as 50 until 21 m away."""
    rule = SpeedLimitRule(ControlConfig())
    sightings = [(29, 50, .66), (28, 50, .66), (27, 50, .74), (26, 50, .74),
                 (24, 50, .74), (21, 50, .74), (13, 30, .76), (10, 30, .84),
                 (8, 30, .85), (6, 30, .85)]
    for distance, value, confidence in sightings:
        sign = TrafficSign("speed_limit", f"{value}", confidence, (400, 200, 420, 220),
                           speed_limit_kmh=value, distance_m=float(distance))
        rule.observe([sign], s_image=30.0 - distance, image_width=640, lane=None)
        rule.advance(30.0 - distance, 0.3)
    rule.advance(31.0, 0.3)
    assert rule.limit_kmh == 30
