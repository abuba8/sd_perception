"""Tracking: identity, distance, speed, and voting on signs and lights."""

from dataclasses import replace

import numpy as np
import pytest

from perception.tracker import ConstantVelocityFilter, LabelVoter, ObjectTracker, iou_matrix
from perception.types import Detection, TrafficLight, TrafficSign

IDS = {"car": 0, "truck": 1, "pedestrian": 2, "cyclist": 3}


def det(x, y=200, w=60, h=50, name="car", conf=0.8):
    return Detection(IDS[name], name, conf, (int(x), int(y), int(x + w), int(y + h)))


def test_iou_matrix_known_values():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    np.testing.assert_allclose(iou_matrix(a, b), [[1.0, 1 / 3, 0.0]])


def test_filter_learns_velocity_from_positions_only():
    kalman = ConstantVelocityFilter(np.array([0.0]), 1.0, 100.0)
    for _ in range(40):
        kalman.predict(0.1, 0.1)
        kalman.update(kalman.position * 0 + (_ + 1) * 0.1 * 5.0, 0.01)
    assert kalman.velocity[0] == pytest.approx(5.0, abs=0.05)


def test_confirmation_and_stable_identity():
    tracker = ObjectTracker(min_hits=2)
    assert tracker.update([det(100)], 0.0) == []           # one sighting may be noise
    ids = {tracker.update([det(100 + 5 * i)], 0.1 * i)[0].track_id for i in range(1, 10)}
    assert ids == {1}


def test_one_frame_false_alarm_never_shows():
    tracker = ObjectTracker(min_hits=2)
    tracker.update([det(100)], 0.0)
    assert tracker.update([], 0.1) == []
    assert tracker.update([det(100)], 0.2) == []


def test_track_coasts_through_an_occlusion_then_dies():
    tracker = ObjectTracker(min_hits=2, max_age=5)
    for i in range(10):
        tracker.update([det(100 + 10 * i)], 0.1 * i)
    for i in range(10, 14):
        (track,) = tracker.update([], 0.1 * i)
        assert track.time_since_update == i - 9
    (back,) = tracker.update([det(240)], 1.4)               # where it should have got to
    assert back.track_id == 1 and back.time_since_update == 0
    for i in range(15, 21):
        tracks = tracker.update([], 0.1 * i)
    assert tracks == []


def test_crossing_objects_keep_their_identity():
    tracker = ObjectTracker(min_hits=1)
    for i in range(21):
        t = i / 10
        tracks = tracker.update([det(100 + 100 * t, y=200, w=40), det(300 - 100 * t, y=230, w=40)], t)
    right_mover = min(tracks, key=lambda t: t.bbox[1])
    assert right_mover.track_id == 1 and right_mover.bbox[0] == pytest.approx(300, abs=8)


def test_a_person_never_becomes_a_car_but_car_and_truck_vote():
    tracker = ObjectTracker(min_hits=1)
    tracker.update([det(100)], 0.0)
    names = {t.class_name for t in tracker.update([det(100, name="pedestrian")], 0.1)
             if t.time_since_update == 0}
    assert names == {"pedestrian"}

    tracker = ObjectTracker(min_hits=1)
    for i, name in enumerate(["car", "car", "truck", "car"]):
        (track,) = tracker.update([det(100, name=name)], 0.1 * i)
        assert (track.class_name, track.detection.class_id) == ("car", 0)


@pytest.mark.parametrize("dt", [0.05, 0.1])
def test_distance_and_closing_speed_use_real_time(dt):
    """A car 40 m ahead closing at 6 m/s, measured with noise."""
    rng = np.random.default_rng(3)
    truth = {}

    def locate(_):
        return truth["x"] + rng.normal(0, 0.4), 1.0 + rng.normal(0, 0.1), 0.4

    tracker = ObjectTracker(locate=locate)
    for i in range(int(3.0 / dt)):
        truth["x"] = 40.0 - 6.0 * i * dt
        tracks = tracker.update([det(100)], i * dt)
    assert tracks[0].distance_m == pytest.approx(truth["x"], abs=0.6)
    assert tracks[0].rel_speed_mps == pytest.approx(-6.0, abs=1.2)
    assert tracks[0].lateral_m == pytest.approx(1.0, abs=0.3)     # 3 sigma: not filtered


def test_speed_is_withheld_until_known():
    tracker = ObjectTracker(min_hits=2, locate=lambda _: (30.0, 0.0, 1.0))
    tracker.update([det(100)], 0.0)
    (track,) = tracker.update([det(100)], 0.1)
    assert track.distance_m == pytest.approx(30.0) and track.rel_speed_mps is None


def test_coasting_moves_the_box_without_counting_a_miss():
    tracker = ObjectTracker(min_hits=2)
    for i in range(10):
        tracker.update([det(100 + 10 * i)], 0.1 * i)
    (track,) = tracker.coast(1.0)
    assert track.bbox[0] == pytest.approx(200, abs=4)
    assert track.time_since_update == 0


# -- voting ---------------------------------------------------------------- #
def light(state, conf=0.8, x=300):
    return TrafficLight(state, conf, (x, 100, x + 10, 130), distance_m=30.0)


def sign(label, limit=None, conf=0.8, x=500):
    return TrafficSign("speed_limit" if limit else "other", label, conf,
                       (x, 100, x + 20, 120), speed_limit_kmh=limit, distance_m=20.0)


def states(voter, sequence):
    return [[item.state for item in voter.update([light(s)])] for s in sequence]


def test_oncoming_car_in_a_bend_is_not_smoothed_into_our_lane():
    """Recorded drive (curves, seed 22): the detector's boxes, 0.3 s apart.

    The last one puts the car 4.5 m to our left. A separate filter for the
    sideways position said 2.0 m, and the car braked fully for nothing.
    """
    boxes = [(64, 236, 84, 248), (74, 236, 93, 248), (85, 236, 107, 250), (98, 236, 121, 251),
             (114, 236, 138, 251), (129, 236, 154, 253), (144, 236, 171, 255),
             (155, 235, 185, 257), (162, 233, 197, 261), (156, 232, 203, 267),
             (122, 228, 198, 283)]
    focal, height = 502.3, 1.22

    def locate(d: Detection) -> tuple[float, float, float]:
        forward = focal * height / (d.bbox[3] - 240)
        return forward, forward * (320 - d.center[0]) / focal, forward ** 2 / (focal * height) + 0.3

    tracker = ObjectTracker(locate=locate)
    for i, box in enumerate(boxes):
        tracks = tracker.update([Detection(0, "car", 0.8, box)], 0.3 * i)
    assert tracks[0].lateral_m == pytest.approx(4.5, abs=0.4)


def test_light_needs_two_sightings_and_changes_quickly():
    voter = LabelVoter(lambda item: item.state)
    seen = states(voter, ["red"] * 5 + ["green"] * 3)
    assert seen[0] == []
    assert seen[1:5] == [["red"]] * 4
    assert seen[7] == ["green"]


def test_single_misreading_is_outvoted():
    voter = LabelVoter(lambda item: item.state)
    assert states(voter, ["red", "red", "red", "green", "red"])[1:] == [["red"]] * 4


def test_unreadable_does_not_beat_a_real_reading():
    voter = LabelVoter(lambda s: s.label, undecided="Unknown sign")
    for label, limit in [("Unknown sign", None)] * 4 + [("30", 30), ("30", 30)]:
        published = voter.update([sign(label, limit)])
    assert published[0].speed_limit_kmh == 30


def test_two_signs_vote_separately_and_disappear():
    voter = LabelVoter(lambda s: s.label, max_missed=1)
    for _ in range(2):
        published = voter.update([sign("30", 30, x=500), sign("50", 50, x=560)])
    assert {s.speed_limit_kmh for s in published} == {30, 50}
    assert len(voter.update([])) == 2
    assert voter.update([]) == []


def test_voter_follows_a_sign_that_jumps_as_we_pass_it():
    """Highway drive, 0.3 s between looks: an 80 sign moves two box widths."""
    def sign(label: str, x: int, size: int) -> TrafficSign:
        return TrafficSign("speed_limit", label, 0.75, (x, 205, x + size, 205 + size), 80, 20.0)

    voter = LabelVoter(lambda s: s.label, undecided="Unknown sign")
    assert voter.update([sign("80 km/h", 469, 19)]) == []
    published = voter.update([sign("80 km/h", 515, 26)])
    assert [s.label for s in published] == ["80 km/h"]

    # A different reading that far away is a different sign.
    voter.reset()
    voter.update([sign("80 km/h", 469, 19)])
    assert voter.update([sign("Yield", 515, 26)]) == []


def test_a_confirmed_label_does_not_jump_to_an_unreadable_neighbour():
    voter = LabelVoter(lambda s: s.label, undecided="Unknown sign")
    for _ in range(2):
        voter.update([sign("Stop", x=400)])
    for _ in range(3):
        published = voter.update([sign("Unknown sign", x=470)])      # 3.5 widths away
        assert all(s.label != "Stop" for s in published if s.bbox[0] == 470)


def test_a_misread_look_does_not_hide_the_voted_label():
    """The wide reach compares with what won the vote, not with the last look."""
    voter = LabelVoter(lambda s: s.label, undecided="Unknown sign")
    for label, x in [("Stop", 400), ("Stop", 402), ("Unknown sign", 404)]:
        voter.update([sign(label, x=x)])
    (published,) = voter.update([sign("Stop", x=450)])
    assert published.label == "Stop" and published.bbox[0] == 450


@pytest.mark.parametrize("new_x, new_size", [(430, 20), (560, 12)])   # inwards; shrinking
def test_signs_are_only_followed_outwards_and_growing(new_x, new_size):
    voter = LabelVoter(lambda s: s.label, centre=(320.0, 120.0))
    for _ in range(2):
        voter.update([sign("Stop", x=500)])
    other = TrafficSign("stop", "Stop", 0.8, (new_x, 100, new_x + new_size, 100 + new_size))
    assert all(s.bbox[0] == 500 for s in voter.update([other]))


def test_lights_can_be_limited_to_the_normal_reach():
    voter = LabelVoter(lambda item: item.state, agreeing_reach=LabelVoter.REACH)
    states(voter, ["green"] * 2)
    published = voter.update([light("green", x=380)])
    assert all(item.bbox[0] == 300 for item in published)


def test_repeats_keep_the_time_they_were_seen_and_the_raw_distance():
    voter = LabelVoter(lambda s: s.label)
    for t, distance in [(0.0, 20.0), (0.2, 16.0)]:
        (*_, published) = voter.update(
            [replace(sign("Stop"), seen_at_s=t, distance_m=distance)]) or [None]
    assert (published.seen_at_s, published.distance_m) == (0.2, 16.0)
    (repeat,) = voter.update([])
    assert (repeat.seen_at_s, repeat.distance_m) == (0.2, 16.0)
