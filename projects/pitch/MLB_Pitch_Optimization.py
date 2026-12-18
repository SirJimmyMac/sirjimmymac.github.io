"""Baseball pitch physics, optimization, Statcast download, and interactive explorer in one file.

Run one of these:
  python3 MLB_Pitch_Optimization.py explore    interactive simulate / sweep menu
  python3 MLB_Pitch_Optimization.py optimize   optimize every pitch type, write pitch_results.csv
  python3 MLB_Pitch_Optimization.py fetch      download 2025 Statcast data into data/
  python3 MLB_Pitch_Optimization.py skubal     optimize Tarik Skubal's pitches inside his own 2025 ranges
  python3 MLB_Pitch_Optimization.py skubal-viz  write a 3D animation (skubal_<code>.html) for each of his pitches
  python3 MLB_Pitch_Optimization.py skubal-check  physics check: model movement vs Skubal's measured Statcast movement
  python3 MLB_Pitch_Optimization.py selftest   physics and numerics self-tests
  python3 MLB_Pitch_Optimization.py skubal-all  everything (the play-button default): data, self-tests, physics
                                               check, both optimizations, animations, and summary.md
  Add --zone to optimize / skubal / skubal-viz to make every pitch target the strike zone (default: fastballs
  target the zone, breaking and offspeed pitches target a chase band just outside it).
  python3 MLB_Pitch_Optimization.py compare    run gradient, Bayesian, annealing, and genetic search on every pitch type
  python3 MLB_Pitch_Optimization.py skubal-compare  the same comparison on Skubal's own pitches

Sections:
  1. Physics: the differentiable flight model (gravity, drag, Magnus force)
  2. Pitch settings: per-pitch bounds, starting values, and break direction
  3. Reward: strike-zone score plus break
  4. Optimizer: runs the reward for every pitch type
  5. Statcast download: pulls 2025 pitch data with pybaseball
  6. Explorer: type in inputs or sweep one input, with plots
  7. Command line entry point
"""
import os
import sys
import time
import warnings

import diffrax
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax
import pandas as pd

# =============================================================================
# 1. PHYSICS
# Coordinates (SI units): x is horizontal across the plate, with the same sign as Statcast plate_x and pfx_x
# (positive = catcher's right, first-base side); y points from the release point toward home plate; z points up.
# Together with the spin-axis convention below (Statcast spin_axis + 180), omega x v gives movement with the
# same signs as Statcast. The ball leaves the hand at (RELEASE_X, 0, RELEASE_HEIGHT) and is integrated until
# it reaches the front of the plate, PLATE_DISTANCE away. set_release() sets these for a specific pitcher.
# =============================================================================

MASS = 0.145  # kg
RADIUS = 0.0366  # m
AIR_DENSITY = 1.225  # kg/m^3
GRAVITY = 9.81  # m/s^2
DRAG_COEFF = 0.35
AREA = jnp.pi * RADIUS**2

FT = 0.3048  # m
RELEASE_X = 0.0  # m, release side (generic pitcher: middle of the rubber)
RELEASE_HEIGHT = 1.8  # m
PLATE_DISTANCE = 16.6  # m, release point to front of home plate (generic: about 6.5 ft of extension)
MPH_TO_MPS = 0.44704


def set_release(release_x_ft, release_z_ft, extension_ft):
    """Use a specific pitcher's release point (Statcast release_pos_x, release_pos_z, release_extension, in feet).
    The front of the plate is 17 in in front of the plate's back tip, and the rubber is 60.5 ft from that tip."""
    global RELEASE_X, RELEASE_HEIGHT, PLATE_DISTANCE
    RELEASE_X = release_x_ft * FT
    RELEASE_HEIGHT = release_z_ft * FT
    PLATE_DISTANCE = (60.5 - extension_ft - 17.0 / 12.0) * FT
    jax.clear_caches()  # compiled functions captured the old geometry
    print(f"Release point: x {release_x_ft:+.2f} ft, height {release_z_ft:.2f} ft, extension {extension_ft:.2f} ft "
          f"-> {PLATE_DISTANCE:.2f} m to the plate")

# 1 ms output grid. The slowest pitch in the explorer (40 mph) reaches the plate in about 0.98 s,
# so the window must be longer than that.
SAVE_TIMES = jnp.linspace(0.0, 1.2, 1201)


def spin_vector(spin_rpm, spin_axis_deg):
    """Spin vector in the x-z plane: 0 deg is pure backspin, 90 deg is pure sidespin."""
    omega = spin_rpm * 2.0 * jnp.pi / 60.0
    axis = jnp.deg2rad(spin_axis_deg)
    return omega * jnp.array([jnp.cos(axis), 0.0, jnp.sin(axis)])


def lift_coefficient(spin_param):
    """Lift coefficient vs spin parameter S = r * omega / v: the bilinear fit to baseball wind-tunnel and
    trajectory data of Sawicki, Hubbard & Stronge, Am. J. Phys. 71, 1152 (2003). C_L = 1.5 S below S = 0.1,
    0.09 + 0.6 S above. (The previous 1 / (2 + 1/S) gave values about 30% lower at typical pitch spins.)"""
    return jnp.where(spin_param < 0.1, 1.5 * spin_param, 0.09 + 0.6 * spin_param)


def acceleration(vel, omega_vec):
    speed = jnp.sqrt(jnp.sum(vel**2) + 1e-12)
    spin_param = RADIUS * jnp.sqrt(jnp.sum(omega_vec**2) + 1e-12) / speed

    f_gravity = jnp.array([0.0, 0.0, -MASS * GRAVITY])
    f_drag = -0.5 * AIR_DENSITY * DRAG_COEFF * AREA * speed * vel

    cross = jnp.cross(omega_vec, vel)
    direction = cross / jnp.sqrt(jnp.sum(cross**2) + 1e-12)
    f_magnus = 0.5 * AIR_DENSITY * lift_coefficient(spin_param) * AREA * speed**2 * direction

    return (f_gravity + f_drag + f_magnus) / MASS


def _derivative(t, state, omega_vec):
    vel = state[3:]
    return jnp.concatenate([vel, acceleration(vel, omega_vec)])


def initial_state(speed_mph, horiz_deg, vert_deg):
    speed = speed_mph * MPH_TO_MPS
    horiz = jnp.deg2rad(horiz_deg)
    vert = jnp.deg2rad(vert_deg)
    vel = speed * jnp.array([
        jnp.cos(vert) * jnp.sin(horiz),
        jnp.cos(vert) * jnp.cos(horiz),
        jnp.sin(vert),
    ])
    return jnp.concatenate([jnp.array([RELEASE_X, 0.0, RELEASE_HEIGHT]), vel])


def simulate(state0, omega_vec, dt0=1e-3):
    solution = diffrax.diffeqsolve(
        diffrax.ODETerm(_derivative),
        diffrax.Tsit5(),
        t0=0.0,
        t1=SAVE_TIMES[-1],
        dt0=dt0,
        y0=state0,
        args=omega_vec,
        saveat=diffrax.SaveAt(ts=SAVE_TIMES),
        stepsize_controller=diffrax.ConstantStepSize(),
    )
    return solution.ys


def run_pitch(params):
    """params = (speed_mph, spin_rpm, spin_axis_deg, horiz_deg, vert_deg); returns the trajectory."""
    state0 = initial_state(params[0], params[3], params[4])
    return simulate(state0, spin_vector(params[1], params[2]))


def plate_crossing(states):
    """Linearly interpolate the state at the moment the ball reaches the plate.
    Returns NaN if the trajectory never reaches the plate within SAVE_TIMES, instead of
    extrapolating from samples that do not cross it."""
    past_plate = states[:, 1] >= PLATE_DISTANCE
    reached = jnp.any(past_plate)
    k = jnp.maximum(jnp.argmax(past_plate), 1)  # index 0 is the release point, never past the plate
    before, after = states[k - 1], states[k]
    frac = (PLATE_DISTANCE - before[1]) / (after[1] - before[1])
    crossing = before + frac * (after - before)
    return jnp.where(reached, crossing, jnp.nan)


def plate_state(params):
    return plate_crossing(run_pitch(params))


# =============================================================================
# 2. PITCH SETTINGS
# Speed and spin ranges are the 5th-95th percentiles of 2025 Statcast data;
# start values are medians. objective is which break the reward maximizes.
# =============================================================================

# start_axis is the circular mean of Statcast spin_axis + 180 for right-handed pitchers (2025 data).
# break_sign is the direction the reward favors: the sign of the median Statcast movement for right-handers
# (pfx_x for horizontal pitches, pfx_z for vertical ones). FO's median is about zero, so its sign is weak.
PITCHES = {
    "FF": dict(name="Four-seam fastball", objective="vertical", start_axis=34.1, break_sign=1,
               speed_range=(90.3, 98.6), spin_range=(2058, 2588), start_speed=94.5, start_spin=2324),
    "SI": dict(name="Sinker", objective="horizontal", start_axis=44.6, break_sign=-1,
               speed_range=(89.0, 98.0), spin_range=(1917, 2453), start_speed=94.0, start_spin=2189),
    "FC": dict(name="Cutter", objective="horizontal", start_axis=6.1, break_sign=1,
               speed_range=(85.0, 94.7), spin_range=(2089, 2750), start_speed=89.7, start_spin=2408),
    "SL": dict(name="Slider", objective="horizontal", start_axis=293.7, break_sign=1,
               speed_range=(81.1, 90.6), spin_range=(2049, 2816), start_speed=86.4, start_spin=2432),
    "ST": dict(name="Sweeper", objective="horizontal", start_axis=242.6, break_sign=1,
               speed_range=(77.5, 87.0), spin_range=(2177, 3043), start_speed=82.7, start_spin=2601),
    "SV": dict(name="Slurve", objective="horizontal", start_axis=229.7, break_sign=1,
               speed_range=(77.9, 86.0), spin_range=(2109, 3053), start_speed=81.9, start_spin=2528),
    "CU": dict(name="Curveball", objective="vertical", start_axis=222.7, break_sign=-1,
               speed_range=(73.3, 85.1), spin_range=(2113, 3115), start_speed=79.9, start_spin=2588,
               start_vert=3.0),
    "KC": dict(name="Knuckle curve", objective="vertical", start_axis=217.8, break_sign=-1,
               speed_range=(76.6, 88.2), spin_range=(2066, 2940), start_speed=82.9, start_spin=2500),
    "CS": dict(name="Slow curve", objective="vertical", start_axis=275.8, break_sign=-1,
               speed_range=(48.8, 75.5), spin_range=(1107, 2785), start_speed=71.9, start_spin=2366,
               start_vert=3.0),
    # Changeups and splitters are rewarded for LESS rise than a fastball (break_sign -1). The data median is
    # positive, but a changeup works by sinking relative to fastball rise, so this sign is a convention.
    "CH": dict(name="Changeup", objective="vertical", start_axis=61.7, break_sign=-1,
               speed_range=(79.0, 91.1), spin_range=(1255, 2266), start_speed=86.3, start_spin=1792),
    "FS": dict(name="Splitter", objective="vertical", start_axis=57.8, break_sign=-1,
               speed_range=(81.3, 92.7), spin_range=(738, 1892), start_speed=86.3, start_spin=1379),
    "FO": dict(name="Forkball", objective="vertical", start_axis=86.2, break_sign=-1,
               speed_range=(80.4, 86.1), spin_range=(425, 1398), start_speed=83.1, start_spin=1121),
}


# Spin efficiency: the fraction of a pitch's total spin that is "active", i.e. produces movement (the rest is
# gyro spin along the direction of travel). Source: Baseball Savant Active Spin leaderboard, 2025
# (https://baseballsavant.mlb.com/leaderboard/active-spin?year=2025&csv=true), median across pitchers per type.
# FO has no Savant data; it uses the changeup value, which is an assumption.
SPIN_EFFICIENCY = {
    "FF": 0.913, "SI": 0.868, "FC": 0.467, "SL": 0.313, "ST": 0.502, "SV": 0.554,
    "CU": 0.726, "KC": 0.726, "CS": 0.726, "CH": 0.911, "FS": 0.861, "FO": 0.911,
}
# Where each pitch should finish (assumption, not from the data). Fastballs aim for the strike zone;
# breaking balls and offspeed pitches aim for just outside it, where batters chase.
TARGET_ROLE = {
    "FF": "zone", "SI": "zone", "FC": "zone",
    "SL": "chase", "ST": "chase", "SV": "chase", "CU": "chase", "KC": "chase", "CS": "chase",
    "CH": "chase", "FS": "chase", "FO": "chase",
}
for _code, _cfg in PITCHES.items():
    _cfg["efficiency"] = SPIN_EFFICIENCY[_code]
    _cfg["target"] = TARGET_ROLE[_code]


def pitch_for_hand(cfg, hand, mirror_axis=True):
    """Adjust a right-handed pitch config for a left-handed pitcher. The 2025 data shows the spin axis is
    mirrored (axis -> 360 - axis) and horizontal movement flips sign; vertical movement does not change.
    mirror_axis=False keeps start_axis as given (use it when the axis was measured from the left-hander himself)."""
    if hand == "R":
        return cfg
    out = dict(cfg)
    if mirror_axis:
        out["start_axis"] = (360.0 - cfg["start_axis"]) % 360.0
    if cfg["objective"] == "horizontal":
        out["break_sign"] = -cfg["break_sign"]
    return out


AXIS_WINDOW_DEG = 25.0  # spin axis may vary this far from the pitch's data-derived tilt


def pitch_bounds(cfg):
    """Optimizer bounds: speed and spin from the 2025 data, spin axis within AXIS_WINDOW_DEG of the pitch's
    data-derived tilt (otherwise it drifts to pure backspin or sidespin), and small release-angle ranges."""
    axis = cfg["start_axis"]
    eff = cfg["efficiency"]  # spin ranges are total spin; the model works in active spin
    lower = jnp.array([cfg["speed_range"][0], cfg["spin_range"][0] * eff, axis - AXIS_WINDOW_DEG, -4.0, -5.0])
    upper = jnp.array([cfg["speed_range"][1], cfg["spin_range"][1] * eff, axis + AXIS_WINDOW_DEG, 4.0, 5.0])
    return lower, upper


def pitch_start_params(cfg):
    """Starting pitch in the model's units: speed (mph), ACTIVE spin (rpm), axis (deg), release angles (deg)."""
    return jnp.array([cfg["start_speed"], cfg["start_spin"] * cfg["efficiency"], cfg["start_axis"], 0.0,
                      cfg.get("start_vert", 0.0)])


def pitch_break_axis(cfg):
    """Index into the plate-crossing state: 0 is horizontal (x), 2 is vertical (z)."""
    return 0 if cfg["objective"] == "horizontal" else 2


# Tarik Skubal, 2025 regular season (Statcast, pitcher id 669373). Ranges are 5th-95th percentiles,
# starts are medians. Splitters (3 pitches) are left out because there is too little data.
# These hard-coded numbers are the fallback; load_skubal() replaces them (and adds his own spin axis, release
# point, and measured movement) from data/statcast_2025.csv when that file exists.
SKUBAL_ID = 669373
SKUBAL_STATS = {
    "FF": dict(speed_range=(95.6, 99.6), spin_range=(2204, 2499), start_speed=97.6, start_spin=2356),
    "SI": dict(speed_range=(95.4, 99.3), spin_range=(2115, 2387), start_speed=97.3, start_spin=2248),
    "CH": dict(speed_range=(85.6, 90.7), spin_range=(1681, 2003), start_speed=88.0, start_spin=1833),
    "SL": dict(speed_range=(87.5, 92.9), spin_range=(2106, 2356), start_speed=90.0, start_spin=2236),
    "CU": dict(speed_range=(78.7, 84.3), spin_range=(2334, 2648), start_speed=81.0, start_spin=2518),
}
# Skubal's own active spin (fraction of total spin), Baseball Savant Active Spin leaderboard, 2025
# (https://baseballsavant.mlb.com/leaderboard/active-spin?year=2025&csv=true, row for entity_id 669373).
SKUBAL_EFFICIENCY = {"FF": 0.901, "SI": 0.868, "CH": 0.793, "CU": 0.538, "SL": 0.326}
# Fallback release point when the Statcast file is not available. APPROXIMATE (a typical left-hander's release);
# load_skubal() replaces it with his medians of release_pos_x, release_pos_z, release_extension.
SKUBAL_RELEASE_FALLBACK = dict(release_x=1.8, release_z=5.9, extension=6.5)
SKUBAL_PITCHES = {code: pitch_for_hand({**PITCHES[code], **stats, "efficiency": SKUBAL_EFFICIENCY[code]}, "L")
                  for code, stats in SKUBAL_STATS.items()}


def circular_mean_deg(angles):
    a = np.deg2rad(np.asarray(angles, dtype=float))
    return float(np.rad2deg(np.arctan2(np.mean(np.sin(a)), np.mean(np.cos(a)))) % 360.0)


def load_skubal(path=os.path.join("data", "statcast_2025.csv")):
    """Skubal's pitch configs, release point, and measured movement from the downloaded Statcast file.
    Returns (pitches, release, measured). measured[code] = (median pfx_x, median pfx_z) in inches, or {} if
    the file is missing. Falls back to the hard-coded tables (with a message) when the data is not there."""
    fallback = (SKUBAL_PITCHES, SKUBAL_RELEASE_FALLBACK, {})
    if not os.path.exists(path):
        print(f"{path} not found: using the hard-coded Skubal ranges, league spin axes, and an APPROXIMATE "
              "release point. Run `fetch` to use his real data.")
        return fallback
    df = pd.read_csv(path)
    if "pitcher" not in df.columns:
        print(f"{path} has no 'pitcher' column (it came from an older fetch): using the hard-coded tables. "
              "Delete data/ and re-run `fetch`.")
        return fallback
    df = df[df["pitcher"] == SKUBAL_ID]
    if df.empty:
        print(f"No pitches from pitcher {SKUBAL_ID} in {path}: using the hard-coded tables.")
        return fallback

    release = dict(release_x=float(df["release_pos_x"].median()), release_z=float(df["release_pos_z"].median()),
                   extension=float(df["release_extension"].median()))
    pitches, measured = {}, {}
    for code in SKUBAL_STATS:
        g = df[df["pitch_type"] == code].dropna(subset=["release_speed", "release_spin_rate", "spin_axis"])
        if len(g) < 30:
            print(f"  {code}: only {len(g)} pitches in the data, using the hard-coded numbers")
            pitches[code] = SKUBAL_PITCHES[code]
            continue
        q = lambda col, pct: float(np.percentile(g[col], pct))
        cfg = {**PITCHES[code],
               "speed_range": (q("release_speed", 5), q("release_speed", 95)), "start_speed": q("release_speed", 50),
               "spin_range": (q("release_spin_rate", 5), q("release_spin_rate", 95)),
               "start_spin": q("release_spin_rate", 50),
               "start_axis": (circular_mean_deg(g["spin_axis"]) + 180.0) % 360.0,  # same convention as PITCHES
               "efficiency": SKUBAL_EFFICIENCY[code]}
        pitches[code] = pitch_for_hand(cfg, "L", mirror_axis=False)  # his own axis: already a left-hander's
        if {"pfx_x", "pfx_z"} <= set(g.columns):
            measured[code] = (float(g["pfx_x"].median()) * 12.0, float(g["pfx_z"].median()) * 12.0)
    print(f"Skubal data: {len(df)} pitches from {path}")
    return pitches, release, measured


def setup_skubal():
    pitches, release, measured = load_skubal()
    set_release(release["release_x"], release["release_z"], release["extension"])
    return pitches, measured


# =============================================================================
# 3. REWARD
# Reward = strike score + small weight on break. The break weight is kept low so
# that 20 in of break is worth less than losing the strike.
# =============================================================================

INCH = 0.0254  # m
HALF_WIDTH = 8.5 * INCH + RADIUS  # plate half-width plus ball radius
ZONE_BOTTOM = 1.5 * 0.3048 - RADIUS  # 1.5 ft
ZONE_TOP = 3.5 * 0.3048 + RADIUS  # 3.5 ft
SHARPNESS = 50.0  # per meter; larger gives sharper zone edges
STRIKE_WEIGHT = 1.0
BREAK_WEIGHT = 0.02  # per inch of break


def to_physical(theta, lower, upper):
    return lower + (upper - lower) * jax.nn.sigmoid(theta)


def to_unconstrained(params, lower, upper):
    # Clip so starting values at a bound (e.g. spin axis 0) still have a finite logit
    u = jnp.clip((params - lower) / (upper - lower), 1e-4, 1.0 - 1e-4)
    return jnp.log(u / (1.0 - u))


def strike_score(crossing):
    """Smooth 0-1 score that is near 1 when the plate crossing is inside the zone."""
    x, z = crossing[0], crossing[2]
    sig = jax.nn.sigmoid
    return (
        sig(SHARPNESS * (HALF_WIDTH - jnp.abs(x)))
        * sig(SHARPNESS * (z - ZONE_BOTTOM))
        * sig(SHARPNESS * (ZONE_TOP - z))
    )


def in_zone(crossing):
    x, z = crossing[0], crossing[2]
    return (jnp.abs(x) <= HALF_WIDTH) & (z >= ZONE_BOTTOM) & (z <= ZONE_TOP)


def reference_path(params):
    """The same release with spin set to zero (gravity and drag still act): the path the break is measured
    from. Returns rows of (x, y, z) up to the plate."""
    states = np.asarray(run_pitch(jnp.asarray(params).at[1].set(0.0)))
    return states[states[:, 1] <= PLATE_DISTANCE][:, :3]


def no_spin_crossing(params):
    """Plate crossing for the same release with spin set to zero. Drag still acts, so drag's effect on the
    path is removed from the break and only the spin-caused movement is left."""
    return plate_state(params.at[1].set(0.0))


def break_inches(params, axis):
    """Signed spin-only break along one axis (0 = horizontal, 2 = vertical), in inches. It is the plate crossing
    minus the plate crossing for the same release with no spin, which matches how Statcast's pfx is defined
    (movement caused by spin, not by gravity or drag). Same frame as Statcast pfx_x / pfx_z."""
    crossing = plate_state(params)
    ref = no_spin_crossing(params)
    return (crossing[axis] - ref[axis]) / INCH


# Where each pitch should finish. Assumption, not from the data: fastballs try to finish in the zone;
# breaking balls and offspeed pitches try to finish just OUTSIDE it, where batters chase.
# Horizontal breakers aim for the side they break toward; vertical ones aim for just below the zone.
CHASE_NEAR_IN = 1.0  # inches outside the zone edge where the chase band starts
CHASE_FAR_IN = 6.0  # inches outside the zone edge where the chase band ends
CHASE_FALLOFF = 0.05  # m; how fast the chase score fades with distance from the band (about 2 in)
CHASE_PULL = 0.5  # reward per meter of distance from a chase pitch's band; keeps a gradient even far away


def chase_distance(crossing, cfg):
    """Distance (m) from the chase band. Zero inside the band."""
    x, z = crossing[0], crossing[2]
    near = CHASE_NEAR_IN * INCH
    far = CHASE_FAR_IN * INCH
    if cfg["objective"] == "horizontal":
        x_out = cfg["break_sign"] * x
        d_x = jnp.maximum(HALF_WIDTH + near - x_out, 0.0) + jnp.maximum(x_out - (HALF_WIDTH + far), 0.0)
        d_z = jnp.maximum(ZONE_BOTTOM - z, 0.0) + jnp.maximum(z - ZONE_TOP, 0.0)
        return d_x + d_z
    # band is z in [ZONE_BOTTOM - far, ZONE_BOTTOM - near]
    d_z = jnp.maximum(z - (ZONE_BOTTOM - near), 0.0) + jnp.maximum((ZONE_BOTTOM - far) - z, 0.0)
    d_x = jnp.maximum(jnp.abs(x) - HALF_WIDTH, 0.0)
    return d_z + d_x


def target_score(crossing, cfg):
    """Smooth 0-1 score for finishing on the pitch's target. Zone pitches: inside the strike zone.
    Chase pitches: in a band just outside the zone, on the side the pitch breaks toward (horizontal) or below (vertical)."""
    if cfg["target"] == "zone":
        return strike_score(crossing)
    return jnp.exp(-(chase_distance(crossing, cfg) / CHASE_FALLOFF) ** 2)


def in_target(crossing, cfg):
    """Hard version of target_score (True/False), used for reporting."""
    x, z = crossing[0], crossing[2]
    if cfg["target"] == "zone":
        return in_zone(crossing)
    near = CHASE_NEAR_IN * INCH
    far = CHASE_FAR_IN * INCH
    if cfg["objective"] == "horizontal":
        x_out = cfg["break_sign"] * x
        return (x_out >= HALF_WIDTH + near) & (x_out <= HALF_WIDTH + far) & (z >= ZONE_BOTTOM) & (z <= ZONE_TOP)
    return (z <= ZONE_BOTTOM - near) & (z >= ZONE_BOTTOM - far) & (jnp.abs(x) <= HALF_WIDTH)


def zone_distance(crossing):
    """Distance (m) from the strike zone. Zero inside it."""
    x, z = crossing[0], crossing[2]
    return (jnp.maximum(jnp.abs(x) - HALF_WIDTH, 0.0)
            + jnp.maximum(ZONE_BOTTOM - z, 0.0) + jnp.maximum(z - ZONE_TOP, 0.0))


def reward(params, cfg):
    """Target score plus a small weight on the spin-caused break in the direction the pitch breaks.
    The linear pull toward the target matters: far from the target the sigmoid/Gaussian scores are flat, so
    their gradient vanishes and the break term alone would steer the pitch further away (it did, for the
    changeup in zone-only mode, before this term was added for zone pitches)."""
    crossing = plate_state(params)
    value = STRIKE_WEIGHT * target_score(crossing, cfg)
    if cfg["target"] == "chase":
        value = value - CHASE_PULL * chase_distance(crossing, cfg)
    else:
        value = value - CHASE_PULL * zone_distance(crossing)
    return value + BREAK_WEIGHT * cfg["break_sign"] * break_inches(params, pitch_break_axis(cfg))


# =============================================================================
# 4. OPTIMIZER
# Adam on unconstrained values, mapped to each pitch's bounds. Runs every pitch type
# and reports break, strike, and how often nearby release conditions still strike.
# =============================================================================

OPT_STEPS = 400
LEARNING_RATE = 0.05
RESULTS_PATH = "pitch_results.csv"


OPT_STARTS = 8  # the median pitch plus this many - 1 random starts, all optimized together


def optimize_pitch(cfg, starts=OPT_STARTS, seed=0):
    """Adam from several starting pitches at once (the median pitch plus random ones). Returns the best."""
    lower, upper = pitch_bounds(cfg)

    def loss_one(theta):
        return -reward(to_physical(theta, lower, upper), cfg)

    # Each start's loss depends only on its own theta, so the gradient of the sum is the per-start gradients.
    def loss_all(thetas):
        return jnp.sum(jax.vmap(loss_one)(thetas))

    loss_and_grad = jax.jit(jax.value_and_grad(loss_all))

    rng = np.random.default_rng(seed)
    random_starts = rng.uniform(np.asarray(lower), np.asarray(upper), size=(starts - 1, len(lower)))
    physical = np.vstack([np.asarray(pitch_start_params(cfg)), random_starts]).astype(np.float32)
    thetas = jax.vmap(lambda p: to_unconstrained(p, lower, upper))(jnp.asarray(physical))

    opt = optax.adam(LEARNING_RATE)
    opt_state = opt.init(thetas)
    for _ in range(OPT_STEPS):
        _, grad = loss_and_grad(thetas)
        updates, opt_state = opt.update(grad, opt_state)
        thetas = optax.apply_updates(thetas, updates)

    finals = jax.vmap(lambda t: to_physical(t, lower, upper))(thetas)
    rewards = jax.vmap(lambda p: reward(p, cfg))(finals)
    return finals[int(jnp.argmax(rewards))]


def robustness(params, cfg, n=200, seed=0):
    """Fraction of nearby pitches (small release-condition noise) that still finish on the pitch's target."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, [1.0, 0.0, 0.0, 0.5, 0.5], size=(n, 5))
    samples = jnp.asarray(params) + jnp.asarray(noise)
    crossings = jax.vmap(plate_state)(samples)
    return float(jnp.mean(jax.vmap(lambda c: in_target(c, cfg))(crossings)))


PARAM_NAMES = ["speed", "spin", "axis", "horiz_angle", "vert_angle"]


def limits_hit(params, cfg, tol=0.01):
    """Which parameters ended at (within 1% of) a bound: these are where the bounds, not the physics, set the answer."""
    lower, upper = pitch_bounds(cfg)
    frac = (np.asarray(params) - np.asarray(lower)) / (np.asarray(upper) - np.asarray(lower))
    return ", ".join(f"{n}={'min' if f < tol else 'max'}" for n, f in zip(PARAM_NAMES, frac) if f < tol or f > 1 - tol)


def optimize_all(pitches=PITCHES, out_path=RESULTS_PATH):
    rows, results = [], {}
    for code, cfg in pitches.items():
        params = optimize_pitch(cfg)
        results[code] = params
        crossing = plate_state(params)
        m = np.asarray(metrics(params))
        row = {
            "code": code,
            "pitch": cfg["name"],
            "objective": cfg["objective"],
            "speed_mph": round(float(params[0]), 1),
            "active_spin_rpm": round(float(params[1])),
            "total_spin_rpm": round(float(params[1]) / cfg["efficiency"]),
            "spin_axis_deg": round(float(params[2]), 1),
            "break_in": round(float(break_inches(params, pitch_break_axis(cfg))), 1),
            "horiz_break_in": round(float(m[2]), 1),
            "vert_break_in": round(float(m[3]), 1),
            "plate_x_in": round(float(m[0]), 1),
            "plate_z_ft": round(float(m[1]) / FT, 2),
            "in_zone": bool(in_zone(crossing)),
            "target": cfg["target"],
            "on_target": bool(in_target(crossing, cfg)),
            "target_rate_noise": round(robustness(params, cfg), 3),
            "at_limit": limits_hit(params, cfg),
        }
        rows.append(row)
        print(row)

    table = pd.DataFrame(rows)
    table.to_csv(out_path, index=False)
    print()
    print(table.to_string(index=False))
    print(f"\nSaved {out_path}")
    return table, results


def all_zone(pitches):
    """Copy of the pitch configs with every pitch targeting the strike zone (the --zone option)."""
    return {code: {**cfg, "target": "zone"} for code, cfg in pitches.items()}


ZONE_ONLY = "--zone" in sys.argv
SUFFIX = "_zone" if ZONE_ONLY else ""


def optimize_generic():
    optimize_all(all_zone(PITCHES) if ZONE_ONLY else PITCHES, out_path=f"pitch_results{SUFFIX}.csv")


def optimize_skubal(zone=None):
    """Optimize each of Skubal's pitches inside his own 2025 ranges, from his own release point."""
    zone = ZONE_ONLY if zone is None else zone
    pitches, _ = setup_skubal()
    return optimize_all(all_zone(pitches) if zone else pitches,
                        out_path=f"skubal_results{'_zone' if zone else ''}.csv")


def check_skubal(out_path="skubal_check.csv", fig_path="skubal_check.png"):
    """Physics check: simulate Skubal's median pitch of each type (his median speed, spin, spin axis, active
    spin, and release point) and compare the model's spin-induced movement with his measured median movement
    (Statcast pfx_x, pfx_z). No fitting: this tests the model as it stands."""
    if not os.path.exists(STATCAST_PATH):
        ensure_data()
    pitches, measured = setup_skubal()
    if not measured:
        print("Needs data/statcast_2025.csv with Skubal's pitches (run `fetch`), so the model has something to be "
              "compared with.")
        return
    rows = []
    for code, cfg in pitches.items():
        if code not in measured:
            continue
        m = np.asarray(metrics(pitch_start_params(cfg)))
        mx, mz = measured[code]
        rows.append({"code": code, "pitch": cfg["name"],
                     "model_hb_in": round(float(m[2]), 1), "measured_hb_in": round(mx, 1),
                     "model_vb_in": round(float(m[3]), 1), "measured_vb_in": round(mz, 1),
                     "miss_in": round(float(np.hypot(m[2] - mx, m[3] - mz)), 1)})
    table = pd.DataFrame(rows)
    table.to_csv(out_path, index=False)
    print(table.to_string(index=False))
    print(f"RMS miss: {np.sqrt(np.mean(table['miss_in'] ** 2)):.1f} in   Saved {out_path}")

    # Movement chart, Statcast style: measured (filled) and model (open), joined by a line per pitch
    fig, ax = plt.subplots(figsize=(6.5, 6))
    for r in rows:
        ax.plot([r["measured_hb_in"], r["model_hb_in"]], [r["measured_vb_in"], r["model_vb_in"]], color="#999999", lw=1)
        ax.plot(r["measured_hb_in"], r["measured_vb_in"], "o", ms=9, color="#257de0")
        ax.plot(r["model_hb_in"], r["model_vb_in"], "o", ms=9, mfc="white", mec="#f47230", mew=2)
        ax.annotate(r["code"], (r["measured_hb_in"], r["measured_vb_in"]), xytext=(6, 5), textcoords="offset points")
    ax.plot([], [], "o", color="#257de0", label="Measured (Statcast median)")
    ax.plot([], [], "o", mfc="white", mec="#f47230", mew=2, label="Model")
    ax.axhline(0, color="#666666", lw=0.8)
    ax.axvline(0, color="#666666", lw=0.8)
    ax.set_xlabel("Horizontal break (in, catcher's view)")
    ax.set_ylabel("Vertical break (in)")
    ax.set_title("Tarik Skubal 2025: model vs measured movement")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, color="#e6e6e6")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=150)
    print(f"Saved {fig_path}")
    plt.close(fig)
    return table


def visualize_skubal(results=None, open_browser=True):
    """Write one 3D animation per Skubal pitch (skubal_<code>.html). Uses the same optimizer settings
    as the skubal mode, so the animations match skubal_results.csv."""
    pitches, _ = setup_skubal()
    if ZONE_ONLY:
        pitches = all_zone(pitches)
    for code, cfg in pitches.items():
        params = results[code] if results is not None else optimize_pitch(cfg)
        print(f"{code} ({cfg['name']})")
        print_metrics(params)
        animate_pitch(params, path=f"skubal_{code}.html", open_browser=open_browser)


# =============================================================================
# 5. STATCAST DOWNLOAD
# Pulls the 2025 regular season one month at a time and combines the files.
# =============================================================================

DATA_DIR = "data"
STATCAST_COLUMNS = [
    "game_date", "pitch_type", "pitch_name", "release_speed", "release_spin_rate",
    "spin_axis", "release_pos_x", "release_pos_y", "release_pos_z", "release_extension",
    "vx0", "vy0", "vz0", "ax", "ay", "az", "pfx_x", "pfx_z", "plate_x", "plate_z",
    "zone", "description", "type", "pitcher", "p_throws",
]
STATCAST_MONTHS = [
    ("2025-03-27", "2025-03-31"),
    ("2025-04-01", "2025-04-30"),
    ("2025-05-01", "2025-05-31"),
    ("2025-06-01", "2025-06-30"),
    ("2025-07-01", "2025-07-31"),
    ("2025-08-01", "2025-08-31"),
    ("2025-09-01", "2025-09-28"),
]


def fetch_statcast():
    import pybaseball  # imported here so the other modes don't need it

    pybaseball.cache.enable()
    os.makedirs(DATA_DIR, exist_ok=True)
    for start, end in STATCAST_MONTHS:
        path = os.path.join(DATA_DIR, f"statcast_{start[:7]}.csv")
        if os.path.exists(path):
            print(f"Skipping {path} (already downloaded)")
            continue
        # Silence only the library's own deprecation and future-warning chatter for this call
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=FutureWarning)
            warnings.simplefilter("ignore", category=DeprecationWarning)
            df = pybaseball.statcast(start, end)
        keep = [c for c in STATCAST_COLUMNS if c in df.columns]
        df[keep].to_csv(path, index=False)
        print(f"{start} to {end}: {len(df)} pitches -> {path}")

    # Monthly files only: "statcast_2025.csv" (the combined file) also starts with "statcast_", and including it
    # would double every pitch on a second run
    frames = [pd.read_csv(os.path.join(DATA_DIR, f)) for f in sorted(os.listdir(DATA_DIR))
              if f.startswith("statcast_2025-") and f.endswith(".csv")]
    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(os.path.join(DATA_DIR, "statcast_2025.csv"), index=False)
    print(f"Combined: {len(combined)} pitches")
    print(combined["pitch_name"].value_counts(dropna=False).to_string())


# =============================================================================
# 6. EXPLORER
# Simulate one pitch from typed-in inputs, or sweep one input across a min and max.
# =============================================================================

# name, label, default min, default max
# Project convention: we do not model pitches slower than 60 mph. The slow curve's speed range
# (CS, in PITCHES) still starts at 48.8 mph from the 2025 percentiles and is kept as-is.
MIN_PITCH_SPEED_MPH = 60.0
EXPLORER_FIELDS = [
    ("speed_mph", "Speed (mph)", MIN_PITCH_SPEED_MPH, 110.0),
    ("spin_rpm", "Active spin (rpm)", 0.0, 4000.0),
    ("spin_axis_deg", "Spin axis (deg)", 0.0, 360.0),
    ("horiz_deg", "Horizontal release angle (deg)", -10.0, 10.0),
    ("vert_deg", "Vertical release angle (deg)", -10.0, 10.0),
]
DEFAULT_CFG = PITCHES["ST"]
SWEEP_POINTS = 41


@jax.jit
def metrics(params):
    """[plate x (in), plate z (m), horizontal break (in), vertical break (in), in zone (1 or 0)].
    Breaks are signed and spin-induced: measured from the same release thrown with no spin (drag still acts)."""
    crossing = plate_state(params)
    ref = no_spin_crossing(params)
    return jnp.array([
        crossing[0] / INCH,
        crossing[2],
        (crossing[0] - ref[0]) / INCH,
        (crossing[2] - ref[2]) / INCH,
        in_zone(crossing).astype(jnp.float32),
    ])


def ask(prompt, default, minimum=None):
    while True:
        text = input(f"{prompt} [{default:g}]: ").strip()
        value = float(text) if text else float(default)
        if minimum is None or value >= minimum:
            return value
        print(f"  Must be at least {minimum:g}.")


def choose_pitch():
    code = input("Pitch code (FF, SI, FC, SL, ST, SV, CU, KC, CS, CH, FS, FO) or blank for a sweeper: ").strip().upper()
    if not code:
        return DEFAULT_CFG
    if code not in PITCHES:
        print(f"Unknown code {code!r}; using the sweeper defaults.")
        return DEFAULT_CFG
    return PITCHES[code]


def print_metrics(params):
    m = np.asarray(metrics(params))
    if np.isnan(m[0]):
        print("  The ball never reaches the plate with these inputs.")
        return
    print(f"  plate x {m[0]:+.1f} in, plate z {m[1]:.2f} m, in zone: {bool(m[4])}")
    print(f"  horizontal break {m[2]:+.1f} in, vertical break {m[3]:+.1f} in")


def plot_pitch(params, path="last_pitch.png"):
    states = np.asarray(run_pitch(params))
    ref = np.asarray(reference_path(params))
    fig, (side, front) = plt.subplots(1, 2, figsize=(11, 4.5))

    arrived = states[:, 1] <= PLATE_DISTANCE
    side.plot(states[arrived, 1], states[arrived, 2], "-", label="Pitch")
    front.plot(states[arrived, 0] / INCH, states[arrived, 2], "-", label="Pitch")
    side.plot(ref[:, 1], ref[:, 2], "--", label="Same release, no spin")
    front.plot(ref[:, 0] / INCH, ref[:, 2], "--", label="Same release, no spin")

    side.axhspan(ZONE_BOTTOM, ZONE_TOP, color="grey", alpha=0.15)
    side.set_xlabel("Distance to plate (m)")
    side.set_ylabel("Height z (m)")
    side.set_title("Side view")
    side.legend()

    front.add_patch(plt.Rectangle(
        (-HALF_WIDTH / INCH, ZONE_BOTTOM), 2 * HALF_WIDTH / INCH, ZONE_TOP - ZONE_BOTTOM,
        fill=False, edgecolor="black", linestyle=":",
    ))
    front.set_xlabel("Horizontal position (in)")
    front.set_ylabel("Height z (m)")
    front.set_title("Front view (dotted box = strike zone)")
    front.set_xlim(-30, 30)
    front.set_ylim(0.0, 2.2)
    front.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"  Saved {path}")
    plt.show()
    plt.close(fig)


def read_pitch_inputs():
    cfg = choose_pitch()
    defaults = np.asarray(pitch_start_params(cfg))
    values = [
        ask(label, default, minimum=MIN_PITCH_SPEED_MPH if i == 0 else None)
        for i, ((_, label, _, _), default) in enumerate(zip(EXPLORER_FIELDS, defaults))
    ]
    return jnp.asarray(values, dtype=jnp.float32)


def simulate_once():
    params = read_pitch_inputs()
    print_metrics(params)
    plot_pitch(params)


# Playback speed buttons: (label, multiplier). 2x plays twice as fast as normal, 0.25x four times slower.
ANIMATION_SPEEDS = [("0.25x", 0.25), ("0.5x", 0.5), ("1x", 1.0), ("2x", 2.0), ("4x", 4.0)]


def animate_pitch(params, path="pitch_animation.html", frames=60, open_browser=True, frame_ms=25):  # frame_ms: ms per frame at 1x; 60 x 25 ms = about 1.5 s per pitch
    """Build an interactive 3D pitch animation with play and pause. Drag to rotate, scroll to zoom.
    Saved as HTML and opened in the browser."""
    import webbrowser
    import plotly.graph_objects as go

    states = np.asarray(run_pitch(params))
    pitch_path = states[states[:, 1] <= PLATE_DISTANCE]
    ref = np.asarray(reference_path(params))
    steps = np.linspace(0, len(pitch_path) - 1, frames).astype(int)
    m = np.asarray(metrics(params))

    zone_x = [-HALF_WIDTH, HALF_WIDTH, HALF_WIDTH, -HALF_WIDTH, -HALF_WIDTH]
    zone_y = [PLATE_DISTANCE] * 5
    zone_z = [ZONE_BOTTOM, ZONE_BOTTOM, ZONE_TOP, ZONE_TOP, ZONE_BOTTOM]

    traces = [
        go.Scatter3d(x=ref[:, 0], y=ref[:, 1], z=ref[:, 2], mode="lines",
                     line=dict(color="grey", dash="dash", width=5), name="Same release, no spin"),
        go.Scatter3d(x=zone_x, y=zone_y, z=zone_z, mode="lines",
                     line=dict(color="black", width=6), name="Strike zone"),
        go.Scatter3d(x=pitch_path[:1, 0], y=pitch_path[:1, 1], z=pitch_path[:1, 2], mode="lines",
                     line=dict(color="royalblue", width=6), name="Pitch"),
        go.Scatter3d(x=pitch_path[:1, 0], y=pitch_path[:1, 1], z=pitch_path[:1, 2], mode="markers",
                     marker=dict(size=8, color="darkorange"), name="Ball"),
    ]

    frame_list = []
    for k, i in enumerate(steps):
        frame_list.append(go.Frame(
            name=str(k),
            data=[
                go.Scatter3d(x=pitch_path[:i + 1, 0], y=pitch_path[:i + 1, 1], z=pitch_path[:i + 1, 2]),
                go.Scatter3d(x=pitch_path[i:i + 1, 0], y=pitch_path[i:i + 1, 1], z=pitch_path[i:i + 1, 2]),
            ],
            traces=[2, 3],
        ))

    layout = go.Layout(
        # Sized to fit a ~620 px frame on a web page: short title, legend in one row under it, buttons in two
        # rows at the bottom, and small margins so the 3D scene gets most of the space
        title=dict(text=f"HB {m[2]:+.1f} in · VB {m[3]:+.1f} in · {'strike' if m[4] else 'ball'}",
                   x=0.01, xanchor="left", y=0.985, yanchor="top", font=dict(size=15)),
        height=600,
        margin=dict(l=0, r=0, t=70, b=90),
        legend=dict(orientation="h", x=0.01, xanchor="left", y=1.01, yanchor="bottom", font=dict(size=11)),
        scene=dict(
            xaxis=dict(title="across plate (m)", range=[-1.0, 1.0]),
            yaxis=dict(title="distance from release (m)", range=[0.0, PLATE_DISTANCE + 0.5]),
            zaxis=dict(title="height (m)", range=[0.0, 2.2]),
            aspectmode="manual",
            dragmode="orbit",  # click and drag rotates the 3D view in any direction
            aspectratio=dict(x=1, y=2.5, z=1),
            camera=dict(eye=dict(x=1.8, y=-2.4, z=0.7)),  # behind and beside the pitcher: whole flight and zone in view
        ),
        updatemenus=[
            dict(
                type="buttons", direction="right", showactive=False, y=-0.02, x=0.01, xanchor="left", yanchor="top",
                buttons=[
                    dict(label="Play", method="animate",
                         args=[None, dict(frame=dict(duration=frame_ms, redraw=True), fromcurrent=True)]),
                    dict(label="Pause", method="animate",
                         args=[[None], dict(mode="immediate", frame=dict(duration=0, redraw=False))]),
                ],
            ),
            dict(
                type="buttons", direction="right", showactive=True, active=2, y=-0.09, x=0.01, xanchor="left",
                yanchor="top",  # second row; active=2 is 1x
                buttons=[
                    dict(label=f"{label}", method="animate",
                         args=[None, dict(frame=dict(duration=int(frame_ms / mult), redraw=True),
                                          fromcurrent=True)])
                    for label, mult in ANIMATION_SPEEDS
                ],
            ),
        ],
    )

    fig = go.Figure(data=traces, frames=frame_list, layout=layout)
    fig.update_layout(uirevision="keep")  # keeps the viewer's rotation and zoom when the animation redraws
    fig.write_html(path, auto_open=False, config={"scrollZoom": True, "displaylogo": False, "responsive": True})
    print(f"  Saved {path}")
    if open_browser:
        webbrowser.open(f"file://{os.path.abspath(path)}")


def animate_once():
    params = read_pitch_inputs()
    print_metrics(params)
    animate_pitch(params)


def sweep_limits(cfg, index):
    """Speed and spin default to the pitch's data range; the other inputs use the general limits."""
    if index == 0:
        return cfg["speed_range"]
    if index == 1:
        return cfg["spin_range"][0] * cfg["efficiency"], cfg["spin_range"][1] * cfg["efficiency"]
    return EXPLORER_FIELDS[index][2], EXPLORER_FIELDS[index][3]


def plot_sweep(label, values, results, path="last_sweep.png"):
    horiz, vert, plate_x, in_zone_flags = results[:, 2], results[:, 3], results[:, 0], results[:, 4]
    fig, (brk, plate) = plt.subplots(1, 2, figsize=(11, 4.5))

    brk.plot(values, horiz, label="Horizontal break")
    brk.plot(values, vert, label="Vertical break")
    brk.axhline(0, color="grey", linewidth=0.8)
    brk.set_xlabel(label)
    brk.set_ylabel("Break vs no spin (in)")
    brk.set_title("Break")
    brk.legend()

    plate.plot(values, plate_x, color="tab:blue", label="Plate x")
    plate.axhspan(-HALF_WIDTH / INCH, HALF_WIDTH / INCH, color="grey", alpha=0.15, label="Zone width")
    plate.scatter(values[in_zone_flags == 1], plate_x[in_zone_flags == 1], color="tab:green", s=14, label="Strike")
    plate.scatter(values[in_zone_flags == 0], plate_x[in_zone_flags == 0], color="tab:red", s=14, label="Ball")
    plate.set_xlabel(label)
    plate.set_ylabel("Horizontal position at plate (in)")
    plate.set_title("Strike or ball")
    plate.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"  Saved {path}")
    plt.show()
    plt.close(fig)


def sweep_once():
    cfg = choose_pitch()
    defaults = np.asarray(pitch_start_params(cfg))

    print("Inputs to sweep:")
    for i, (_, label, _, _) in enumerate(EXPLORER_FIELDS, start=1):
        print(f"  {i}) {label}")
    index = int(input("Pick a number: ").strip()) - 1
    if not 0 <= index < len(EXPLORER_FIELDS):
        print("Not a valid choice.")
        return

    _, label, _, _ = EXPLORER_FIELDS[index]
    lo_default, hi_default = sweep_limits(cfg, index)
    lo = ask(f"Min {label}", lo_default)
    hi = ask(f"Max {label}", hi_default)

    values = np.linspace(lo, hi, SWEEP_POINTS)
    batch = np.tile(defaults, (SWEEP_POINTS, 1))
    batch[:, index] = values
    results = np.asarray(jax.vmap(metrics)(jnp.asarray(batch, dtype=jnp.float32)))

    print(f"\nAt min ({lo:g}):")
    print_metrics(jnp.asarray(batch[0], dtype=jnp.float32))
    print(f"At max ({hi:g}):")
    print_metrics(jnp.asarray(batch[-1], dtype=jnp.float32))
    print(f"Strike rate across the sweep: {results[:, 4].mean():.0%}")
    plot_sweep(label, values, results)


def explore():
    while True:
        choice = input("\n1) Simulate a pitch  2) Sweep one input  3) 3D animation  4) Quit: ").strip()
        if choice == "1":
            simulate_once()
        elif choice == "2":
            sweep_once()
        elif choice == "3":
            animate_once()
        elif choice == "4":
            break
        else:
            print("Enter 1, 2, 3, or 4.")


# =============================================================================
# 4b. METHOD COMPARISON
# Four ways to search the same reward, each limited to the same budget of reward evaluations:
#   Gradient (Adam): follows gradients through the physics model (section 4)
#   Bayesian: fits a Gaussian-process model of the reward and picks promising points (scikit-optimize)
#   Annealing: random moves that are accepted less often as the search cools (SciPy dual_annealing)
#   Genetic: a population that is selected, combined, and mutated (SciPy differential_evolution,
#            an evolutionary algorithm)
# Each method's best pitch is then scored the same way: break, strike, and strike rate under noise.
# =============================================================================

COMPARE_BUDGET = 400
BAYES_MAX_CALLS = 100  # Bayesian optimization is far costlier per evaluation; see search_bayesian
COMPARE_PATH = "method_comparison.csv"


def _reward_fn(cfg):
    return jax.jit(lambda p: reward(p, cfg))


def search_gradient(cfg, _budget):
    # One start, so this is comparable to the other methods. Adam uses one gradient per step, so OPT_STEPS
    # steps are counted as the budget. A gradient costs more than a plain evaluation, so compare the time column too.
    return optimize_pitch(cfg, starts=1), OPT_STEPS


def search_bayesian(cfg, budget):
    from skopt import gp_minimize
    from skopt.space import Real

    lower, upper = pitch_bounds(cfg)
    f = _reward_fn(cfg)
    dims = [Real(float(lo), float(hi)) for lo, hi in zip(lower, upper)]

    def objective(x):
        return -float(f(jnp.asarray(x, dtype=jnp.float32)))

    # A Gaussian process is refit after every evaluation, so the cost per step grows with the number of points:
    # at 400 evaluations one pitch took over 9 minutes (Adam: 10 s). Capped at BAYES_MAX_CALLS evaluations.
    result = gp_minimize(objective, dims, n_calls=min(budget, BAYES_MAX_CALLS), random_state=0)
    return jnp.asarray(result.x, dtype=jnp.float32), len(result.func_vals)


def search_annealing(cfg, budget):
    from scipy.optimize import dual_annealing

    lower, upper = pitch_bounds(cfg)
    f = _reward_fn(cfg)
    bounds = list(zip(map(float, lower), map(float, upper)))

    def objective(x):
        return -float(f(jnp.asarray(x, dtype=jnp.float32)))

    result = dual_annealing(objective, bounds, maxfun=budget, seed=0)
    return jnp.asarray(result.x, dtype=jnp.float32), int(result.nfev)


def search_genetic(cfg, budget):
    from scipy.optimize import differential_evolution

    lower, upper = pitch_bounds(cfg)
    f = _reward_fn(cfg)
    bounds = list(zip(map(float, lower), map(float, upper)))
    popsize = 5
    per_generation = popsize * len(bounds)
    maxiter = budget // per_generation - 1

    def objective(x):
        return -float(f(jnp.asarray(x, dtype=jnp.float32)))

    result = differential_evolution(objective, bounds, popsize=popsize, maxiter=maxiter,
                                    polish=False, seed=0)
    return jnp.asarray(result.x, dtype=jnp.float32), int(result.nfev)


def search_random(cfg, budget):
    """Baseline: sample random pitches within the bounds and keep the best one."""
    lower, upper = pitch_bounds(cfg)
    f = _reward_fn(cfg)
    rng = np.random.default_rng(0)
    samples = rng.uniform(np.asarray(lower), np.asarray(upper), size=(budget, len(lower)))
    scores = [float(f(jnp.asarray(s, dtype=jnp.float32))) for s in samples]
    return jnp.asarray(samples[int(np.argmax(scores))], dtype=jnp.float32), budget


METHODS = {
    "Gradient (Adam)": search_gradient,
    "Bayesian": search_bayesian,
    "Annealing": search_annealing,
    "Genetic": search_genetic,
    "Random (baseline)": search_random,
}


def compare_methods(pitches=None, out_path=COMPARE_PATH):
    """Run every search method on each pitch with the same reward and evaluation budget. Defaults to the
    generic pitch table; skubal-compare passes Skubal's own pitches (after setting his release point)."""
    pitches = PITCHES if pitches is None else pitches
    rows = []
    for code, cfg in pitches.items():
        axis = pitch_break_axis(cfg)
        f = _reward_fn(cfg)  # uses the pitch's target and break direction
        for name, search in METHODS.items():
            t0 = time.perf_counter()
            params, evals = search(cfg, COMPARE_BUDGET)
            seconds = time.perf_counter() - t0
            crossing = plate_state(params)
            row = {
                "code": code,
                "method": name,
                "reward": round(float(f(params)), 3),
                "speed_mph": round(float(params[0]), 1),
                "spin_rpm": round(float(params[1])),
                "spin_axis_deg": round(float(params[2]), 1),
                "break_in": round(float(break_inches(params, axis)), 1),
                "in_zone": bool(in_zone(crossing)),
                "target": cfg["target"],
                "on_target": bool(in_target(crossing, cfg)),
                "target_rate_noise": round(robustness(params, cfg), 3),
                "evaluations": evals,
                "seconds": round(seconds, 2),
            }
            rows.append(row)
            print(row)

    table = pd.DataFrame(rows)
    table.to_csv(out_path, index=False)
    best = table.loc[table.groupby("code")["reward"].idxmax(), ["code", "method", "reward"]]
    print()
    print(table.to_string(index=False))
    print("\nBest method per pitch (highest reward):")
    print(best.to_string(index=False))
    print(f"\nSaved {out_path}")
    return table


def compare_skubal():
    """The method comparison on Skubal's own pitches, from his release point (chase targets as in `skubal`)."""
    pitches, _ = setup_skubal()
    return compare_methods(pitches, out_path="skubal_method_comparison.csv")


# =============================================================================
# 8. SELF-TESTS AND THE FULL PIPELINE
# =============================================================================

STATCAST_PATH = os.path.join(DATA_DIR, "statcast_2025.csv")
NEEDED_COLUMNS = {"pitcher", "p_throws", "pitch_type", "release_speed", "release_spin_rate", "spin_axis",
                  "release_pos_x", "release_pos_z", "release_extension", "pfx_x", "pfx_z"}


def ensure_data():
    """Make sure data/statcast_2025.csv exists and has the columns the Skubal modes need. A download from an
    older version of this file lacks some of them: its files are moved to data/old_download/ (not deleted)
    and the season is downloaded again. Returns True if the data is ready."""
    if os.path.exists(STATCAST_PATH):
        have = set(pd.read_csv(STATCAST_PATH, nrows=1).columns)
        if NEEDED_COLUMNS <= have:
            return True
        print(f"{STATCAST_PATH} is missing {sorted(NEEDED_COLUMNS - have)}; moving the old download to "
              f"{DATA_DIR}/old_download/ and downloading again.")
        old = os.path.join(DATA_DIR, "old_download")
        os.makedirs(old, exist_ok=True)
        for f in os.listdir(DATA_DIR):
            if f.startswith("statcast_") and f.endswith(".csv"):
                os.replace(os.path.join(DATA_DIR, f), os.path.join(old, f))
    try:
        import pybaseball  # noqa: F401
    except ImportError:
        print("pybaseball is not installed (pip install pybaseball), so the 2025 data can't be downloaded. "
              "Continuing with the built-in tables; the physics check needs the data and will be skipped.")
        return False
    print("Downloading the 2025 season from Statcast (one month at a time; this takes a while the first time).")
    fetch_statcast()
    return os.path.exists(STATCAST_PATH)


def selftest():
    """Physics and numerics checks. Prints PASS/FAIL for each and returns a table of the results."""
    global DRAG_COEFF, RELEASE_X
    rows = []

    def check(name, ok, detail):
        rows.append({"test": name, "result": "PASS" if ok else "FAIL", "detail": detail})
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    saved = (DRAG_COEFF, RELEASE_X, RELEASE_HEIGHT, PLATE_DISTANCE)

    # 1. No spin, no drag: the plate crossing must match the projectile solution
    DRAG_COEFF = 0.0
    jax.clear_caches()
    p = jnp.array([90.0, 0.0, 0.0, 1.0, -1.5])
    c = np.asarray(plate_state(p))
    s0 = np.asarray(initial_state(p[0], p[3], p[4]))
    t = (PLATE_DISTANCE - s0[1]) / s0[4]
    exact_x = s0[0] + s0[3] * t
    exact_z = s0[2] + s0[5] * t - 0.5 * GRAVITY * t**2
    err = max(abs(c[0] - exact_x), abs(c[2] - exact_z))
    check("projectile limit (no spin, no drag)", err < 1e-3, f"max error {err * 1000:.3f} mm")
    DRAG_COEFF = saved[0]
    jax.clear_caches()

    # 2. Halving the time step barely changes the plate crossing
    p = jnp.array([94.0, 2200.0, 30.0, 0.0, 0.0])
    s0 = initial_state(p[0], p[3], p[4])
    om = spin_vector(p[1], p[2])
    a = np.asarray(plate_crossing(simulate(s0, om)))
    b = np.asarray(plate_crossing(simulate(s0, om, dt0=5e-4)))
    err = max(abs(a[0] - b[0]), abs(a[2] - b[2])) / INCH
    check("time-step convergence", err < 0.01, f"plate moves {err:.4f} in when the step is halved")

    # 3. Spin direction: backspin rises, topspin drops
    vb_back = float(metrics(jnp.array([94.0, 2200.0, 0.0, 0.0, 0.0]))[3])
    vb_top = float(metrics(jnp.array([80.0, 2200.0, 180.0, 0.0, 3.0]))[3])
    check("backspin rises, topspin drops", vb_back > 5 and vb_top < -5, f"backspin {vb_back:+.1f} in, topspin {vb_top:+.1f} in")

    # 4. Mirror symmetry: a left-hander's mirror image of a right-hander's pitch
    RELEASE_X = -0.6
    jax.clear_caches()
    right = np.asarray(metrics(jnp.array([92.0, 2100.0, 40.0, 1.0, 0.0])))
    RELEASE_X = 0.6
    jax.clear_caches()
    left = np.asarray(metrics(jnp.array([92.0, 2100.0, 320.0, -1.0, 0.0])))
    RELEASE_X = saved[1]
    jax.clear_caches()
    err = max(abs(right[2] + left[2]), abs(right[3] - left[3]))
    check("left/right mirror symmetry", err < 0.05,
          f"HB {right[2]:+.1f} vs {left[2]:+.1f} in, VB {right[3]:+.1f} vs {left[3]:+.1f} in")

    # 5. Autodiff gradient through the ODE solver matches a central finite difference
    cfg = PITCHES["SL"]
    f = lambda q: reward(q, cfg)
    x = jnp.array([86.0, 800.0, 290.0, 0.5, 0.5])
    g = np.asarray(jax.grad(f)(x))
    steps = np.array([0.05, 2.0, 0.1, 0.005, 0.005])  # small enough that curvature doesn't bias the difference
    fd = np.array([(float(f(x.at[i].add(h))) - float(f(x.at[i].add(-h)))) / (2 * h) for i, h in enumerate(steps)])
    # JAX computes in float32 by default, so finite differences carry ~1e-5 of rounding noise: the 1e-3 floor
    # keeps a tiny gradient from failing on noise alone
    rel = np.abs(g - fd) / (np.abs(fd) + 1e-3)
    check("gradient vs finite difference", float(np.max(rel)) < 0.05,
          f"largest relative difference {np.max(rel):.1e} (float32)")

    passed = sum(r["result"] == "PASS" for r in rows)
    print(f"{passed}/{len(rows)} self-tests passed")
    return pd.DataFrame(rows)


def _md_table(df):
    """A pandas table as a Markdown table (no extra packages needed)."""
    df = df.fillna("")
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(map(str, row)) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


SUMMARY_COLUMNS = ["code", "speed_mph", "total_spin_rpm", "spin_axis_deg", "horiz_break_in", "vert_break_in",
                   "plate_x_in", "plate_z_ft", "target", "on_target", "target_rate_noise", "at_limit"]


def skubal_all():
    """Everything, in order: data, self-tests, physics check, both optimizations, animations, summary.md."""
    t0 = time.perf_counter()
    print("=" * 70 + "\n1. Data\n" + "=" * 70)
    have_data = ensure_data()

    print("=" * 70 + "\n2. Self-tests\n" + "=" * 70)
    tests = selftest()

    print("=" * 70 + "\n3. Physics check against Skubal's measured movement\n" + "=" * 70)
    check = check_skubal() if have_data else None

    print("=" * 70 + "\n4. Optimization: fastballs in the zone, other pitches in the chase band\n" + "=" * 70)
    chase_table, chase_params = optimize_skubal(zone=False)

    print("=" * 70 + "\n5. Optimization: every pitch in the strike zone\n" + "=" * 70)
    zone_table, _ = optimize_skubal(zone=True)

    print("=" * 70 + "\n6. 3D animations (chase version)\n" + "=" * 70)
    try:
        visualize_skubal(results=chase_params, open_browser=True)
    except ImportError as err:
        print(f"Skipping the animations ({err}); install it with: pip install plotly")

    lines = ["# Tarik Skubal pitch model: results", "",
             f"Generated by `MLB_Pitch_Optimization.py` (mode `skubal-all`) in {time.perf_counter() - t0:.0f} s.", ""]
    lines += ["## Self-tests", "", _md_table(tests), ""]
    lines += ["## Physics check: model vs Skubal's measured movement (2025 Statcast medians)", ""]
    if check is not None:
        rms = float(np.sqrt(np.mean(check["miss_in"] ** 2)))
        lines += ["No parameters were fitted. Each pitch uses his median speed, spin, spin axis, release point, "
                  "and his Savant active spin.", "", _md_table(check.drop(columns=["pitch"])), "",
                  f"RMS miss: {rms:.1f} in. Chart: `skubal_check.png`.", ""]
    else:
        lines += ["Skipped: the Statcast data was not available (see the message under step 1).", ""]
    lines += ["## Optimized pitches: fastballs in the zone, other pitches in the chase band", "",
              _md_table(chase_table[SUMMARY_COLUMNS]), ""]
    lines += ["## Optimized pitches: every pitch in the strike zone", "", _md_table(zone_table[SUMMARY_COLUMNS]), ""]
    lines += ["`at_limit` lists settings that ended at the edge of their allowed range: there the bounds, not the "
              "physics, decide the answer. `target_rate_noise` is the fraction of 200 slightly varied releases "
              "(1 mph, 0.5 deg) that still land on target.", "",
              "Animations: " + ", ".join(f"`skubal_{c}.html`" for c in chase_params), ""]
    with open("summary.md", "w") as fh:
        fh.write("\n".join(lines))
    print(f"\nSaved summary.md. Done in {time.perf_counter() - t0:.0f} s.")


# =============================================================================
# 7. COMMAND LINE ENTRY POINT
# =============================================================================

MODES = {
    "explore": explore,
    "optimize": optimize_generic,
    "fetch": fetch_statcast,
    "skubal": optimize_skubal,
    "skubal-viz": visualize_skubal,
    "skubal-check": check_skubal,
    "selftest": selftest,
    "skubal-all": skubal_all,
    "compare": compare_methods,
    "skubal-compare": compare_skubal,
}

# Mode used when the file is run with no arguments (for example, from the editor's play button).
# Change this to any mode name in MODES. "explore" needs typed input, so it is not a good default for a play button.
DEFAULT_MODE = "skubal-all"

if __name__ == "__main__":
    # Editors such as VS Code can start the script from a different folder (for example "/"), which breaks
    # the relative paths for data/ and the output files. Always run from the folder this file lives in.
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    mode = args[0] if args else DEFAULT_MODE
    if mode not in MODES:
        print(__doc__)
        sys.exit(1)
    MODES[mode]()
