"""Every tuning knob of the controller, in one place, with units.

The defaults assume the vehicle in sim/web/js/vehicle.js. Sections follow
the data flow: vehicle -> lane memory -> steering -> speed -> obstacles ->
signs and lights.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ControlConfig:
    """Parameters of ``DrivingController``."""

    # --- vehicle (facts, not preferences) -----------------------------------
    wheelbase_m: float = 2.7
    max_wheel_angle_rad: float = 0.5        # road-wheel angle at |steer| = 1
    camera_to_rear_axle_m: float = 1.5      # camera sits this far ahead of it
    camera_to_bumper_m: float = 2.05       # front bumper, ahead of the camera
    ego_width_m: float = 1.8
    max_accel_mps2: float = 3.0             # at throttle = 1
    max_brake_mps2: float = 8.0             # at brake = 1
    camera_focal_ratio: float = 502.3 / 640.0  # fx / image width, for bearings

    # --- timing -------------------------------------------------------------
    nominal_dt_s: float = 0.1               # used on the first step only
    max_dt_s: float = 0.5                   # longer gaps are treated as this
    max_latency_s: float = 1.0              # image age we are willing to undo

    # --- lane memory --------------------------------------------------------
    lane_min_confidence: float = 0.25       # below this a lane is not used
    lane_good_confidence: float = 0.6       # above this no slowing down
    lane_filter_tau_s: float = 0.15         # smoothing of new measurements
    lane_jump_m: float = 0.9                # sudden shift that looks like a mistake
    lane_jump_accept_s: float = 0.5         # ...unless it persists this long
    lane_min_width_m: float = 2.2           # implausible widths are ignored
    lane_max_width_m: float = 6.0
    lane_blind_ok_s: float = 0.8            # drive on memory at full speed
    lane_blind_stop_s: float = 3.0          # then slow down, and stop after this
    lane_blind_stop_m: float = 22.0         # or after this much blind travel

    # --- taking over from a human (takeover.py) -----------------------------
    takeover_steady_s: float = 0.6          # all must look well this long
    takeover_min_width_m: float = 3.2       # narrower is a shoulder or parking bay
    takeover_max_offset_m: float = 1.0      # from the middle of the lane
    takeover_max_slope: float = 0.2         # of the lane, seen from the car (11 deg)
    takeover_lane_m: float = 3.0            # road at least this wide is another lane

    # --- steering -----------------------------------------------------------
    lateral_method: str = "pure_pursuit"    # or "stanley"
    lookahead_base_m: float = 4.0           # measured from the rear axle
    lookahead_time_s: float = 0.6           # extra lookahead per m/s
    lookahead_min_m: float = 5.0
    lookahead_max_m: float = 18.0
    feedback_gain: float = 0.85             # 1 = plain pure pursuit
    curvature_tau_s: float = 0.3            # smoothing of feed-forward curvature
    stanley_gain: float = 1.2               # 1/s, lateral error -> angle
    stanley_softening_mps: float = 2.0      # keeps Stanley calm at low speed
    steer_tau_s: float = 0.08               # low-pass on the wheel angle
    steer_rate_rad_s: float = 0.6           # road-wheel slew limit
    max_steer_lat_accel_mps2: float = 4.0   # never ask for more than this

    # --- speed --------------------------------------------------------------
    default_speed_limit_kmh: float = 50.0   # until a sign says otherwise
    max_speed_mps: float = 22.0             # hard cap whatever the signs say
    speed_limit_margin: float = 0.95        # aim for this fraction of the limit
    comfort_accel_mps2: float = 1.8
    comfort_decel_mps2: float = 2.0
    curve_lat_accel_mps2: float = 2.0       # v^2 * curvature is kept below this
    sight_decel_mps2: float = 3.0           # must be able to stop in seen lane
    speed_kp: float = 0.8                   # 1/s, speed error -> acceleration
    speed_ki: float = 0.15                  # 1/s^2
    speed_integral_limit_mps2: float = 1.0
    coast_band_mps2: float = 0.15           # tiny decelerations use no brake
    jerk_up_mps3: float = 3.0               # how fast acceleration may rise
    jerk_down_mps3: float = 12.0            # how fast it may fall
    urgent_decel_mps2: float = 4.0          # a wish beyond this is urgent, so...
    urgent_jerk_mps3: float = 30.0          # ...the brakes build up faster
    hold_brake: float = 0.4                 # pedal while standing still
    standstill_mps: float = 0.2

    # --- following (IDM) ----------------------------------------------------
    idm_time_headway_s: float = 1.5
    idm_min_gap_m: float = 3.0              # bumper to bumper at standstill
    idm_accel_mps2: float = 1.8
    idm_decel_mps2: float = 2.5
    max_follow_decel_mps2: float = 6.0      # beyond that it is an emergency

    # --- obstacles ----------------------------------------------------------
    distance_noise_ratio: float = 0.12      # 1-sigma error as a share of range
    distance_noise_floor_m: float = 0.4
    lateral_noise_ratio: float = 0.04       # of |lateral|
    lateral_noise_floor_m: float = 0.15
    lane_curvature_noise: float = 0.0003    # 1/m, 1-sigma error of the lane's c2
    obstacle_confirm_hits: int = 3          # frames before we react
    obstacle_confirm_hits_near: int = 2     # ...when closer than the next knob
    obstacle_near_m: float = 12.0
    obstacle_memory_s: float = 1.0          # coast this long without detections
    obstacle_safety_sigmas: float = 0.5     # shorten gaps by this much doubt
    corridor_margin_m: float = 0.1          # side clearance: enter corridor
    corridor_hysteresis_m: float = 0.4      # extra clearance needed to leave it
    pedestrian_margin_m: float = 0.5        # extra side clearance for people
    pedestrian_gap_m: float = 4.0           # stop this far from a pedestrian
    pedestrian_min_speed_mps: float = 0.35  # slower than this is "standing"
    pedestrian_horizon_s: float = 3.0       # look this far into the future
    pedestrian_caution_clearance_m: float = 3.2  # closer to our path: ease off
    pedestrian_caution_speed_mps: float = 8.0
    pedestrian_time_margin_s: float = 1.0   # we must be past this long before
    oncoming_persist_s: float = 0.5         # in our lane this long: truly head-on
    emergency_ttc_s: float = 1.2
    emergency_decel_mps2: float = 4.5       # required deceleration that triggers
    emergency_release_decel_mps2: float = 1.5
    emergency_min_gap_m: float = 1.0        # aim to stop at least this short

    # --- second opinion from segmentation (clearance.py) --------------------
    clearance_short_m: float = 15.0         # free road shorter than this matters
    clearance_images: int = 3               # images in a row that must agree
    clearance_max_decel_mps2: float = 3.5   # never brake harder for this alone
    clearance_margin_m: float = 1.5         # stop this far before the road ends
    clearance_hold_speed_mps: float = 2.0   # below this, remember who is in front
    clearance_hold_gap_m: float = 8.0       # ...if closer than this
    clearance_beyond_m: float = 4.0         # free road needed past their place
    clearance_unknown_wait_s: float = 15.0  # no proof either way: then creep
    clearance_blocked_wait_s: float = 45.0  # still looks blocked: then creep
    clearance_creep_mps: float = 1.0

    # --- where to stop ------------------------------------------------------
    # The networks do not report stop lines (comma10k labels them as road), so
    # the line is inferred from the sign or light next to it. These offsets are
    # facts about the game's junctions; measure them again for another world.
    stop_sign_beyond_line_m: float = 2.5
    light_beyond_line_m: float = 4.5
    line_margin_m: float = 1.0              # stop the bumper this far before it

    # --- stop signs ---------------------------------------------------------
    stop_sign_min_hits: int = 2             # sightings before we believe it (the
                                            # pipeline already asked for 2 itself)
    stop_sign_suspect_s: float = 1.0        # a first sighting slows us this long
    stop_sign_wait_s: float = 2.0
    stop_reached_m: float = 2.5             # standing within this counts
    stop_sign_same_m: float = 15.0          # closer than this = same sign again
    sign_noise_ratio: float = 0.15
    sign_max_lateral_m: float = 8.0         # further from our lane: not ours
    sign_forget_s: float = 2.0              # unconfirmed sightings expire

    # --- traffic lights -----------------------------------------------------
    light_confirm_evidence: float = 0.6     # summed confidence to accept a state
    light_evidence_tau_s: float = 0.8       # how fast old evidence fades
    light_max_red_decel_mps2: float = 6.0   # harder than this: cannot stop, go on
    light_max_yellow_decel_mps2: float = 3.0
    light_max_lateral_m: float = 9.0
    light_unseen_caution_s: float = 1.0     # green not seen for this long: slow
    light_caution_speed_mps: float = 6.0
    light_deadlock_s: float = 12.0          # stopped, light not visible: creep on
    creep_speed_mps: float = 2.0

    # --- speed limit signs --------------------------------------------------
    limit_min_votes: float = 0.9            # summed confidence for one value
    limit_full_vote_m: float = 15.0         # nearer readings count fully, farther
                                            # ones by (15 m / distance)^4
    limit_same_sign_m: float = 8.0          # readings within this are one sign...
    limit_same_sign_ratio: float = 0.35     # ...or within this share of the range
    limit_vote_ratio: float = 1.5           # winner must beat runner-up by this
