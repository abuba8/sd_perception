"""Closed-loop tests: the controller drives a noisy toy world.

The bounds are looser than typical results but tight enough that a sign error,
a lost filter or a mistuned gain breaks them.
"""

from __future__ import annotations

import math

import pytest

from control.config import ControlConfig
from control.toy_world import (Actor, Light, Noise, Record, Sign, ToyWorld, drive, rms_offset)
from perception.types import CLASS_PEDESTRIAN

STRAIGHT = [(900.0, 0.0)]
CURVES = [(60.0, 0.0), (80.0, 1 / 50), (40.0, 0.0), (80.0, -1 / 50), (100.0, 0.0),
          (60.0, 1 / 25), (120.0, 0.0)]
LATENCIES = [0.1, 0.3]


def collided(log: list[Record]) -> bool:
    return any(r.collided for r in log)


def standing_at(log: list[Record]) -> list[float]:
    """Front-bumper positions where the car came to rest."""
    bumper = ControlConfig().camera_to_rear_axle_m + ControlConfig().camera_to_bumper_m
    return [b.s + bumper for a, b in zip(log, log[1:]) if a.speed > 0.0 and b.speed == 0.0]


@pytest.mark.parametrize("latency", [0.0, *LATENCIES])
@pytest.mark.parametrize("seed", [0, 1])
def test_keeps_the_lane(latency, seed):
    noise = Noise(latency_s=latency)
    straight = drive(ToyWorld(STRAIGHT, noise=noise, seed=seed), 40)
    curves = drive(ToyWorld(CURVES, noise=noise, seed=seed), 60)
    assert rms_offset(straight) < 0.10
    assert rms_offset(curves) < 0.20
    assert max(abs(r.offset) for r in curves) < 0.6
    assert curves[-1].s > 450                      # and actually got somewhere


@pytest.mark.parametrize("latency", LATENCIES)
def test_recovers_from_an_offset_without_oscillating(latency):
    world = ToyWorld(STRAIGHT, noise=Noise(latency_s=latency), start_offset=1.0, speed=10.0)
    log = drive(world, 12)
    assert min(r.offset for r in log) > -0.25      # overshoot
    assert all(abs(r.offset) < 0.2 for r in log if r.t > 5.0)


@pytest.mark.parametrize("latency", LATENCIES)
def test_follows_a_car_of_varying_speed(latency):
    def wave(actor, world, dt):
        actor.speed = 8.0 + 2.0 * math.sin(world.t / 5.0)

    log = drive(ToyWorld(STRAIGHT, [Actor(50, motion=wave)], noise=Noise(latency_s=latency),
                         speed=10.0), 50)
    assert not collided(log)
    settled = [r for r in log if r.t > 15]
    assert 5.0 < min(r.gap for r in settled) and max(r.gap for r in settled) < 40.0
    assert sum(r.mode == "follow" for r in settled) > 0.7 * len(settled)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("latency", LATENCIES)
def test_survives_a_lead_car_braking_hard(latency, seed):
    def brake(actor, world, dt):
        actor.speed = 12.0 if world.t < 10 else max(0.0, 12.0 - 6.0 * (world.t - 10))

    log = drive(ToyWorld(STRAIGHT, [Actor(35, motion=brake)], noise=Noise(latency_s=latency),
                         speed=10.0, seed=seed), 25)
    assert not collided(log)
    assert 1.0 < log[-1].gap < 8.0 and log[-1].speed < 0.5


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("latency", LATENCIES)
def test_stops_once_at_each_stop_sign(latency, seed):
    log = drive(ToyWorld(STRAIGHT, signs=[Sign(120), Sign(220)], noise=Noise(latency_s=latency),
                         speed=10.0, seed=seed), 60)
    stops = standing_at(log)
    assert len(stops) == 2
    for position, sign in zip(stops, (120, 220)):
        assert 1.5 < sign - position < 6.5         # aim: 3.5 (line 2.5 before the sign)
    first_wait = [r for r in log if r.s < 130 and r.speed == 0.0]
    assert 1.5 < len(first_wait) * 0.1 < 3.5
    assert log[-1].s > 300


@pytest.mark.parametrize("seed", range(6))
def test_stops_before_the_line_for_a_sign_first_read_at_25_metres(seed):
    """Three looks per second at 48 km/h: only a handful of sightings remain."""
    noise = Noise(distance_ratio=0.05, distance_bias=0.05, object_dropout=0.1, latency_s=0.0)
    world = ToyWorld(STRAIGHT, signs=[Sign(120)], noise=noise, speed=13.3, seed=seed,
                     sign_range_m=25.0, signs_every=3)
    stops = standing_at(drive(world, 25))
    assert len(stops) == 1 and stops[0] < 120 - 2.5


def test_does_not_drive_into_a_standing_car_that_is_no_longer_detected():
    world = ToyWorld(STRAIGHT, [Actor(100)], speed=10.0, free_space_works=True,
                     objects_visible=lambda t: t < 16.0)
    log = drive(world, 80)
    assert next(r.t for r in log if r.speed == 0.0) < 16.0
    waited = [r for r in log if 16.0 < r.t < 50.0]
    # Noise in the last distances may let it close up a little, not more.
    assert waited[0].gap - waited[-1].gap < 3.0 and min(r.gap for r in waited) > 1.0
    assert log[-1].t > 79.0 and not collided(log)


@pytest.mark.parametrize("free_space_works", [True, False])
def test_drives_on_when_the_undetected_car_has_gone(free_space_works):
    """With proof of a clear road at once; without any proof after a long wait, slowly."""
    def leave(actor, world, dt):
        if world.t > 20.0:
            actor.speed = 15.0

    world = ToyWorld(STRAIGHT, [Actor(100, motion=leave)], speed=10.0,
                     free_space_works=free_space_works, objects_visible=lambda t: t < 16.0)
    log = drive(world, 60)
    start = next(r for r in log if r.t > 16.0 and r.speed > 0.5)
    assert start.t < (24.0 if free_space_works else 40.0)
    if not free_space_works:
        assert max(r.speed for r in log if start.t < r.t < start.t + 3.0) < 1.6
    assert not collided(log) and log[-1].s > 150


def test_slows_for_an_obstacle_that_only_segmentation_sees():
    """A guard for town speeds: 15 m of warning are not enough at 50 km/h."""
    world = ToyWorld(STRAIGHT, [Actor(150)], speed=8.0, free_space_works=True,
                     objects_visible=lambda t: False)
    log = drive(world, 40, ControlConfig(default_speed_limit_kmh=30.0))
    impact = [r.speed for r in log if r.collided]
    assert not impact or impact[0] < 2.0


@pytest.mark.parametrize("latency", LATENCIES)
def test_waits_for_green(latency):
    # A light on the far side of the junction stays in view while waiting.
    light = Light(100, lambda t: "red" if t < 25 else "green", offset=-1.0)
    log = drive(ToyWorld(STRAIGHT, lights=[light], noise=Noise(latency_s=latency), speed=10.0), 45)
    assert all(r.s + 3.6 < 95.5 for r in log if r.t < 25)     # line: 4.5 before the light
    assert next(r.t for r in log if r.t > 25 and r.speed > 1.0) < 28
    assert log[-1].s > 150


def test_does_not_run_through_a_light_it_can_no_longer_see():
    light = Light(100, lambda t: "red", offset=-3.2)          # leaves the view near the line
    log = drive(ToyWorld(STRAIGHT, lights=[light], speed=10.0), 22)
    assert log[-1].speed == 0.0 and log[-1].s + 3.6 < 95.5


@pytest.mark.parametrize("seed", range(4))
def test_stops_for_a_pedestrian_stepping_out(seed):
    def step_out(actor, world, dt):
        if actor.s - world.bumper_s < 20.0:
            actor.speed = 1.8
        actor.offset += actor.speed * dt

    walker = Actor(100, -3.0, CLASS_PEDESTRIAN, motion=step_out)
    log = drive(ToyWorld(STRAIGHT, [walker], noise=Noise(latency_s=0.2), speed=10.0, seed=seed), 25)
    assert not collided(log)
    assert log[-1].s > 110                          # drives on afterwards


@pytest.mark.parametrize("seed", range(3))
def test_people_on_the_pavement_do_not_stop_traffic(seed):
    people = [Actor(60 + 15 * i, -3.5 + 7 * (i % 2), CLASS_PEDESTRIAN) for i in range(8)]
    log = drive(ToyWorld(STRAIGHT, people, speed=10.0, seed=seed), 30)
    assert min(r.speed for r in log[5:]) > 5.0
    assert not any(r.mode == "emergency" for r in log)


@pytest.mark.parametrize("seed", range(3))
def test_oncoming_traffic_in_a_curve_causes_no_braking(seed):
    road = [(60.0, 0.0), (200.0, 1 / 60), (300.0, 0.0)]
    cars = [Actor(100 + 30 * i, 3.5, speed=-8.0) for i in range(8)]
    log = drive(ToyWorld(road, cars, noise=Noise(latency_s=0.2), speed=10.0, seed=seed), 30)
    assert min(r.accel for r in log) > -3.5
    assert not any(r.mode == "emergency" for r in log)


def test_short_lane_dropout_in_a_curve_is_bridged():
    road = [(60.0, 0.0), (200.0, 1 / 60), (300.0, 0.0)]
    log = drive(ToyWorld(road, speed=10.0, lane_visible=lambda t: not 9.0 < t < 10.5), 30)
    assert max(abs(r.offset) for r in log) < 0.6
    assert min(r.speed for r in log if r.t > 1.0) > 5.0


def test_long_lane_loss_ends_in_a_controlled_stop_and_recovers():
    road = [(60.0, 0.0), (200.0, 1 / 60), (300.0, 0.0)]
    log = drive(ToyWorld(road, speed=10.0, lane_visible=lambda t: not 9.0 < t < 20.0), 35)
    blind = [r for r in log if 16.0 < r.t < 20.0]
    assert all(r.speed == 0.0 for r in blind)
    assert max(abs(r.offset) for r in log) < 1.5
    assert max(abs(b.steer - a.steer) for a, b in zip(log, log[1:])) < 0.15
    assert log[-1].speed > 5.0


def test_obeys_speed_limit_signs():
    signs = [Sign(150, "speed_limit", 30), Sign(300, "speed_limit", 50)]
    log = drive(ToyWorld(STRAIGHT, signs=signs, speed=10.0), 60)
    assert all(r.speed < 32 / 3.6 for r in log if 155 < r.s < 280)
    assert max(r.speed for r in log if r.s > 320) > 40 / 3.6
