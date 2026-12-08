#!/usr/bin/env python3
"""
IcePredict — a stochastic game engine for NHL win probabilities
================================================================
PHYS 7321 Computational Physics, Fall 2026 · James McMillen

Everything in one file. Commands:

    python icepredict.py                      # asks for a date and predicts its games
    python icepredict.py test                 # 1-min offline check on a synthetic league
    python icepredict.py backtest             # download data, fit, test on unseen seasons, figures
    python icepredict.py backtest --jax       # same, with the JAX Monte Carlo engine
    python icepredict.py benchmark            # Python vs NumPy vs JAX runtime + MC convergence
    python icepredict.py predict 2027-01-15   # predict every game on a date

Options: --first-season 2008 (more history), --no-moneypuck (NHL API only),
         --moneypuck-csv PATH (manually downloaded MoneyPuck file), --refresh-moneypuck

Install:  pip install numpy pandas scipy scikit-learn matplotlib requests jax

Data: game results, schedules, shots, goalies and penalties from the official
NHL API (api-web.nhle.com); expected goals, Corsi, Fenwick, high-danger shots,
special-teams xG and goals saved above expected from MoneyPuck.com
(https://moneypuck.com/data.htm; free for non-commercial use - please credit
MoneyPuck.com). Synthetic data is used ONLY by the `test` command, is labeled
on every output, and is refused by the real backtest.

Instead of asking a classifier "who wins?", the game is modeled as a
state-dependent stochastic process (Poisson scoring rates from a Bayesian
attack/defense model, score effects, pulled goalies, overtime, shootout) and
simulated 100,000 times. It is compared against dynamic Elo, a closed-form
Poisson model, logistic regression, a neural network, gradient boosting and an
optimized ensemble, using strictly chronological train / validation / test
seasons with bootstrap confidence intervals.

Sections
  1. Settings                     6. Monte Carlo game engine
  2. Data (NHL API)               7. Machine learning, metrics, ensemble
  3. Dynamic Elo                  8. Backtest pipeline
  4. Pregame features             9. Figures
  5. Bayesian Poisson model      10. Synthetic league (offline test)
                                 11. Commands
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
import threading
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.optimize import differential_evolution, minimize
from scipy.stats import poisson as poisson_dist
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402



# =============================================================================
# 1. SETTINGS
# =============================================================================

class config:
    """Experiment settings (edit here)."""

    # A season is labeled by the year it starts: 2024 means 2024-25.
    # Default: the 3-on-3 overtime era (2015-16 onward). `--first-season 2008`
    # extends the training data back to 2008-09 (4-on-4 OT era; see notes).
    FIRST_SUPPORTED_SEASON = 2008
    SEASONS = list(range(2015, 2027))       # 2015-16 ... 2026-27 (to date)
    THREE_ON_THREE_OT_FROM = 2015           # OT engine is calibrated on these seasons

    # Chronological partition (by season label).
    TRAIN_SEASONS = list(range(2015, 2023)) # 2015-16 ... 2022-23: model fitting
    VALIDATION_SEASON = 2023                # 2023-24: hyperparameters + ensemble weights
    TEST_SEASONS = [2024, 2025, 2026]       # 2024-25 ... 2026-27: untouched until the end

    GAME_TYPES = {2, 3}                     # 2 = regular season, 3 = playoffs
    FINAL_STATES = {"OFF", "FINAL"}
    MIN_GAMES = 10                          # games a team must have played this season
    RECENT_GAMES = 10
    GOALIE_PRIOR_SHOTS = 300                # Bayesian prior strength for save %
    RANDOM_SEED = 7

    API = "https://api-web.nhle.com/v1"
    DOWNLOAD_WORKERS = 2                    # parallel boxscore downloads (be polite)
    REQUEST_INTERVAL = 0.25                 # min seconds between NHL API requests (all threads)
    MAX_MISSING_FRACTION = 0.01             # stop instead of training on incomplete data

    # MoneyPuck.com game-by-game team data (free for non-commercial use; credit
    # MoneyPuck.com wherever results built on it are shown).
    USE_MONEYPUCK = True
    MONEYPUCK_URL = "https://moneypuck.com/moneypuck/playerData/careers/gameByGame/all_teams.csv"
    MONEYPUCK_MAX_AGE_DAYS = 3              # re-download the (large) file after this
    MONEYPUCK_CSV = None                    # path to a manually downloaded all_teams.csv
    ROOT = Path(__file__).resolve().parent / "icepredict_output"
    CACHE = ROOT / "data" / "raw"
    PROCESSED = ROOT / "data" / "processed"
    RESULTS = ROOT / "results"
    FIGURES = ROOT / "figures"

    # Monte Carlo settings
    MC_SIMS_BACKTEST = 10_000               # per game, ~0.5% MC error on probabilities
    MC_SIMS_PREDICT = 100_000               # per game for live predictions
    MC_DT = 0.5                             # minutes per time step

    # Approximate arena coordinates (latitude, longitude) by team abbreviation.
    ARENAS = {
        "ANA": (33.8078, -117.8765), "ARI": (33.4255, -111.9320),
        "UTA": (40.7683, -111.9011), "BOS": (42.3662, -71.0621),
        "BUF": (42.8750, -78.8764),  "CGY": (51.0374, -114.0519),
        "CAR": (35.8033, -78.7220),  "CHI": (41.8807, -87.6742),
        "COL": (39.7487, -105.0077), "CBJ": (39.9693, -83.0061),
        "DAL": (32.7905, -96.8103),  "DET": (42.3411, -83.0553),
        "EDM": (53.5469, -113.4979), "FLA": (26.1584, -80.3256),
        "LAK": (34.0430, -118.2673), "MIN": (44.9448, -93.1010),
        "MTL": (45.4961, -73.5693),  "NSH": (36.1592, -86.7785),
        "NJD": (40.7334, -74.1711),  "NYI": (40.7110, -73.7250),
        "NYR": (40.7505, -73.9934),  "OTT": (45.2969, -75.9272),
        "PHI": (39.9012, -75.1720),  "PIT": (40.4396, -79.9893),
        "SJS": (37.3327, -121.9010), "SEA": (47.6221, -122.3540),
        "STL": (38.6268, -90.2027),  "TBL": (27.9427, -82.4518),
        "TOR": (43.6435, -79.3791),  "VAN": (49.2778, -123.1089),
        "VGK": (36.1029, -115.1784), "WSH": (38.8981, -77.0209),
        "WPG": (49.8928, -97.1436),
        # Relocated / renamed franchises that appear in 2008+ data
        "ATL": (33.7573, -84.3963),  "PHX": (33.5319, -112.2611),
    }

    # MoneyPuck abbreviations -> NHL API abbreviations
    MONEYPUCK_ABBREV = {"T.B": "TBL", "N.J": "NJD", "L.A": "LAK", "S.J": "SJS"}

    # Set at run time and printed on every figure.
    DATA_LABEL = "NHL API"

    @classmethod
    def make_folders(cls):
        for folder in (cls.CACHE, cls.PROCESSED, cls.RESULTS, cls.FIGURES):
            folder.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 2. DATA: download NHL schedules/boxscores, flatten to one row per game
# =============================================================================
# Download NHL schedules and boxscores and flatten them into one game table.
#
# Every game becomes one row with final and regulation scores, shots, power-play
# goals, penalty minutes and goalie lines. Raw JSON is cached in data/raw so the
# API is hit only once per game.

_rate_lock = threading.Lock()
_next_request = [0.0]
_backoff_until = [0.0]


def _wait_for_turn():
    """Global rate limiter shared by all download threads."""
    with _rate_lock:
        now = time.monotonic()
        start = max(now, _next_request[0], _backoff_until[0])
        _next_request[0] = start + config.REQUEST_INTERVAL
    time.sleep(max(0.0, start - time.monotonic()))


def download_json(url, cache_name, refresh=False, attempts=8):
    """GET a JSON document, cache it, and back off politely when rate-limited (HTTP 429)."""
    path = config.CACHE / cache_name
    if path.exists() and not refresh:
        try:
            return json.loads(path.read_text())
        except json.JSONDecodeError:
            pass  # a damaged file from an interrupted run: download it again
    for attempt in range(attempts):
        _wait_for_turn()
        try:
            response = requests.get(url, timeout=30)
            if response.status_code == 429 or response.status_code >= 500:
                retry_after = response.headers.get("Retry-After", "")
                wait = float(retry_after) if retry_after.isdigit() else min(5 * 2 ** attempt, 120)
                with _rate_lock:  # pause every thread, not just this one
                    _backoff_until[0] = max(_backoff_until[0], time.monotonic() + wait)
                if attempt == 0 or wait >= 40:
                    print(f"    server busy (HTTP {response.status_code}); pausing {wait:.0f} s...")
                continue
            response.raise_for_status()
            data = response.json()
            break
        except (requests.ConnectionError, requests.Timeout):
            time.sleep(min(5 * 2 ** attempt, 120))
    else:
        raise requests.RequestException(f"gave up after {attempts} attempts: {url}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)  # never leave a half-written cache file
    return data


def season_of(day):
    return day.year if day.month >= 7 else day.year - 1


def get_week(start_day, refresh=False):
    text = start_day.isoformat()
    data = download_json(f"{config.API}/schedule/{text}", f"schedule/{text}.json", refresh)
    games = []
    for day in data.get("gameWeek", []):
        for game in day.get("games", []):
            game["officialDate"] = day["date"]
            games.append(game)
    return games


def get_schedule(season, refresh_after):
    day, last_day = date(season, 9, 20), date(season + 1, 6, 30)
    games = {}
    while day <= last_day:
        refresh = day + timedelta(days=7) >= refresh_after
        for game in get_week(day, refresh=refresh):
            if game.get("gameType") in config.GAME_TYPES:
                games[game["id"]] = game
        day += timedelta(days=7)
    return list(games.values())


def get_games_on_date(day):
    return [
        g for g in get_week(day, refresh=True)
        if g["officialDate"] == day.isoformat() and g.get("gameType") in config.GAME_TYPES
    ]


def get_boxscore(game_id):
    return download_json(f"{config.API}/gamecenter/{game_id}/boxscore", f"games/{game_id}.json")


# ---------------------------------------------------------------------------

def _toi_minutes(toi):
    minutes, _, seconds = str(toi or "0:00").partition(":")
    return int(minutes or 0) + int(seconds or 0) / 60.0


def _goalies(side_stats):
    goalies = side_stats.get("goalies", [])
    starters = [g for g in goalies if g.get("starter")]
    if not starters:
        starters = sorted(goalies, key=lambda g: _toi_minutes(g.get("toi")), reverse=True)
    saves = shots = 0
    for g in goalies:
        if "shotsAgainst" in g:
            saves += int(g.get("saves", 0))
            shots += int(g["shotsAgainst"])
        else:
            s, _, a = str(g.get("saveShotsAgainst", "0/0")).partition("/")
            saves += int(s or 0)
            shots += int(a or 0)
    return int(starters[0]["playerId"]), saves, shots


def _team_name(team):
    return f"{team['placeName']['default']} {team['commonName']['default']}"


def flatten_game(scheduled, box):
    last_period = (box.get("gameOutcome") or scheduled.get("gameOutcome") or {}).get(
        "lastPeriodType", "REG")
    row = {
        "game_id": int(box["id"]),
        "season": int(str(box.get("season", scheduled.get("season")))[:4]),
        "game_type": int(scheduled["gameType"]),
        "date": box["gameDate"],
        "start_utc": scheduled["startTimeUTC"],
        "neutral": bool(scheduled.get("neutralSite", False)),
        "last_period": last_period,
    }
    for side, key in [("home", "homeTeam"), ("away", "awayTeam")]:
        team = box[key]
        stats = box["playerByGameStats"][key]
        skaters = stats.get("forwards", []) + stats.get("defense", [])
        starter, saves, shots_against = _goalies(stats)
        row.update({
            f"{side}_id": int(team["id"]),
            f"{side}_abbrev": team["abbrev"],
            f"{side}_name": _team_name(team),
            f"{side}_goals": int(team["score"]),
            f"{side}_shots": int(team.get("sog", 0)),
            f"{side}_pp_goals": sum(int(p.get("powerPlayGoals", 0)) for p in skaters),
            f"{side}_pim": sum(int(p.get("pim", 0)) for p in skaters),
            f"{side}_starter": starter,
            f"{side}_saves": saves,
            f"{side}_shots_against": shots_against,
        })
    # Regulation score: an OT or shootout winner gets exactly one extra goal.
    home_won = row["home_goals"] > row["away_goals"]
    extra = 1 if last_period in {"OT", "SO"} else 0
    row["home_reg_goals"] = row["home_goals"] - (extra if home_won else 0)
    row["away_reg_goals"] = row["away_goals"] - (extra if not home_won else 0)
    row["home_win"] = int(home_won)
    return row


def scheduled_row(scheduled):
    """Pre-game information for an upcoming game (no result columns)."""
    home, away = scheduled["homeTeam"], scheduled["awayTeam"]
    return {
        "game_id": int(scheduled["id"]),
        "season": int(str(scheduled["season"])[:4]),
        "game_type": int(scheduled["gameType"]),
        "date": scheduled["officialDate"],
        "start_utc": scheduled["startTimeUTC"],
        "neutral": bool(scheduled.get("neutralSite", False)),
        "home_id": int(home["id"]), "away_id": int(away["id"]),
        "home_abbrev": home["abbrev"], "away_abbrev": away["abbrev"],
        "home_name": _team_name(home), "away_name": _team_name(away),
    }


def load_games(seasons=None, before=None, refresh=False):
    """Return a DataFrame of completed games (sorted by start time).

    `before` (a date) excludes that date and everything after it.
    """
    seasons = seasons or config.SEASONS
    full_history = before is None
    before = before or date.today()
    out_file = config.PROCESSED / ("games.csv" if full_history else f"games_before_{before}.csv")

    refresh_after = min(before, date.today()) - timedelta(days=14)
    scheduled = []
    for season in seasons:
        print(f"  schedule {season}-{str(season + 1)[-2:]}")
        scheduled.extend(get_schedule(season, refresh_after))

    done = [
        g for g in scheduled
        if g.get("gameState") in config.FINAL_STATES
        and datetime.strptime(g["officialDate"], "%Y-%m-%d").date() < before
    ]
    # Download missing boxscores (cached ones are skipped, so an interrupted run resumes).
    def cached(game_id):
        return (config.CACHE / f"games/{game_id}.json").exists()

    missing = [g["id"] for g in done if not cached(g["id"])]
    if missing:
        print(f"  {len(done) - len(missing):,} boxscores already cached; downloading {len(missing):,} "
              f"(~{len(missing) * config.REQUEST_INTERVAL / 60:.0f} min at a polite rate; "
              "safe to stop with Ctrl+C and rerun later)...")

        def fetch(game_id):
            try:
                get_boxscore(game_id)
                return None
            except requests.RequestException as error:
                return game_id, str(error)

        failed = []
        with ThreadPoolExecutor(config.DOWNLOAD_WORKERS) as pool:
            for i, result in enumerate(pool.map(fetch, missing), start=1):
                if result:
                    failed.append(result)
                if i % 500 == 0:
                    print(f"  boxscores {i:,}/{len(missing):,}" + (f"  ({len(failed)} failed)" if failed else ""))
        if failed:
            print(f"  retrying {len(failed)} failed downloads slowly...")
            time.sleep(30)
            failed = [r for r in (fetch(game_id) for game_id, _ in failed) if r]
        if len(failed) > config.MAX_MISSING_FRACTION * len(done):
            raise SystemExit(
                f"\n{len(failed):,} boxscores could not be downloaded (the NHL server is rate-limiting).\n"
                f"Everything downloaded so far is saved. Wait ~15 minutes and run the same command again;\n"
                f"it will continue where it stopped. (Not training on incomplete data.)")
        for game_id, error in failed[:5]:
            print(f"  could not download {game_id}: {error}")

    rows, skipped = [], []
    for g in sorted(done, key=lambda g: g["startTimeUTC"]):
        if not cached(g["id"]):
            skipped.append((g["id"], "boxscore not downloaded"))
            continue
        try:
            rows.append(flatten_game(g, get_boxscore(g["id"])))
        except (KeyError, ValueError, IndexError, TypeError, json.JSONDecodeError) as error:
            skipped.append((g["id"], repr(error)))
    if skipped:
        print(f"  skipped {len(skipped)} games with unusable boxscores (listed in data_validation.json)")
    games = pd.DataFrame(rows).sort_values("start_utc").reset_index(drop=True)
    games["source"] = "nhl_api"   # provenance: never mixed with synthetic data
    games.attrs["skipped"] = skipped
    games.to_csv(out_file, index=False)
    return games



# ---------------------------------------------------------------------------
# MoneyPuck.com team game-by-game data (expected goals, Corsi, Fenwick, ...)
# Credit: MoneyPuck.com. Free for non-commercial use.

MP_REQUIRED = ["gameId", "season", "playerTeam", "home_or_away", "situation",
               "iceTime", "xGoalsFor", "xGoalsAgainst", "goalsFor", "goalsAgainst",
               "shotsOnGoalFor", "shotsOnGoalAgainst", "shotAttemptsFor", "shotAttemptsAgainst",
               "unblockedShotAttemptsFor", "unblockedShotAttemptsAgainst",
               "highDangerShotsFor", "highDangerShotsAgainst"]
MP_OPTIONAL = ["position", "gameDate", "opposingTeam", "playoffGame"]
# short name -> MoneyPuck column, and which game situations we keep for it
MP_METRICS = {
    "all": {"xgf": "xGoalsFor", "xga": "xGoalsAgainst", "gf": "goalsFor", "ga": "goalsAgainst",
            "sf": "shotsOnGoalFor", "sa": "shotsOnGoalAgainst",
            "hdf": "highDangerShotsFor", "hda": "highDangerShotsAgainst"},
    "5on5": {"cf": "shotAttemptsFor", "ca": "shotAttemptsAgainst",
             "ff": "unblockedShotAttemptsFor", "fa": "unblockedShotAttemptsAgainst"},
    "5on4": {"xgf": "xGoalsFor", "toi": "iceTime"},     # power play
    "4on5": {"xga": "xGoalsAgainst", "toi": "iceTime"},  # penalty kill
}


def moneypuck_file(refresh=False):
    """Return a path to all_teams.csv: manual file > fresh cache > download > stale cache."""
    if config.MONEYPUCK_CSV:
        path = Path(config.MONEYPUCK_CSV).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"--moneypuck-csv file not found: {path}")
        print(f"  MoneyPuck: using manually provided file {path}")
        return path
    path = config.CACHE / "moneypuck" / "all_teams.csv"
    age_days = (time.time() - path.stat().st_mtime) / 86400 if path.exists() else None
    if path.exists() and not refresh and age_days < config.MONEYPUCK_MAX_AGE_DAYS:
        print(f"  MoneyPuck: cached file ({age_days:.1f} days old)")
        return path
    print("  MoneyPuck: downloading all_teams.csv (large file, one-time)...")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        with requests.get(config.MONEYPUCK_URL, stream=True, timeout=60,
                          headers={"User-Agent": "IcePredict student project (non-commercial)"}) as r:
            r.raise_for_status()
            done = 0
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
                    done += len(chunk)
                    if done % (50 << 20) < (1 << 20):
                        print(f"    {done >> 20} MB")
        tmp.replace(path)
        return path
    except requests.RequestException as error:
        if path.exists():
            print(f"  MoneyPuck download failed ({error}); using the older cached copy "
                  f"({age_days:.0f} days old).")
            return path
        print(f"  MoneyPuck download failed: {error}\n"
              "  -> Download all_teams.csv yourself from https://moneypuck.com/data.htm\n"
              "     ('Game By Game' team data) and rerun with --moneypuck-csv PATH,\n"
              "     or use --no-moneypuck to run with NHL API data only.")
        return None


def load_moneypuck(path):
    """Read, validate and reshape MoneyPuck data to one wide row per gameId."""
    header = list(pd.read_csv(path, nrows=0).columns)
    missing = [c for c in MP_REQUIRED if c not in header]
    if missing:
        raise ValueError(f"MoneyPuck file is missing expected columns {missing}. "
                         f"Columns found: {header[:30]}...")
    usecols = MP_REQUIRED + [c for c in MP_OPTIONAL if c in header]
    mp = pd.read_csv(path, usecols=usecols, low_memory=False)
    report = {"rows_read": int(len(mp))}
    if "position" in mp:
        team_rows = mp["position"].astype(str).str.lower().str.contains("team")
        if team_rows.any():          # only filter if the expected "Team Level" label exists
            mp = mp[team_rows]
    mp = mp[mp["situation"].isin(MP_METRICS)]
    if mp.empty:
        raise ValueError("MoneyPuck file has no rows with situation in "
                         f"{list(MP_METRICS)}; the file format may have changed.")
    mp["home_or_away"] = mp["home_or_away"].astype(str).str.upper()
    mp = mp[mp["home_or_away"].isin(["HOME", "AWAY"])]
    mp["gameId"] = pd.to_numeric(mp["gameId"], errors="coerce")
    mp = mp.dropna(subset=["gameId"])
    mp["gameId"] = mp["gameId"].astype("int64")

    key = ["gameId", "home_or_away", "situation"]
    dup = mp.duplicated(key, keep="last")
    report["duplicate_rows_dropped"] = int(dup.sum())
    mp = mp[~dup]

    pieces = []
    for situation, metrics in MP_METRICS.items():
        part = mp[mp["situation"] == situation]
        for side in ("HOME", "AWAY"):
            p = part[part["home_or_away"] == side].set_index("gameId")
            cols = {src: f"mp_{side.lower()}_{short}_{situation}" for short, src in metrics.items()}
            pieces.append(p[list(cols)].rename(columns=cols))
            if situation == "all":
                pieces.append(p[["playerTeam"]].rename(columns={"playerTeam": f"mp_{side.lower()}_team"}))
    wide = pd.concat(pieces, axis=1)
    numeric = [c for c in wide.columns if not c.endswith("_team")]
    wide[numeric] = wide[numeric].apply(pd.to_numeric, errors="coerce")
    for side in ("home", "away"):
        wide[f"mp_{side}_team"] = wide[f"mp_{side}_team"].replace(config.MONEYPUCK_ABBREV)
    season_counts = mp[mp["situation"] == "all"].groupby("season")["gameId"].nunique()
    report.update({
        "games": int(len(wide)),
        "games_per_season": {int(k): int(v) for k, v in season_counts.items()},
        "missing_values": {c: int(n) for c, n in wide[numeric].isna().sum().items() if n},
    })
    return wide, report


def merge_moneypuck(games, wide):
    """Join MoneyPuck columns onto the NHL game table by gameId and check agreement."""
    merged = games.merge(wide, left_on="game_id", right_index=True, how="left")
    have = merged["mp_home_xgf_all"].notna() & merged["mp_away_xgf_all"].notna()
    merged["mp_available"] = have
    # MoneyPuck goals exclude the shootout "goal" that the NHL adds to the winner.
    so = merged["last_period"].eq("SO")
    nhl_home = merged["home_goals"] - (so & (merged["home_win"] == 1))
    nhl_away = merged["away_goals"] - (so & (merged["home_win"] == 0))
    agree = (merged["mp_home_gf_all"] == nhl_home) & (merged["mp_away_gf_all"] == nhl_away)
    team_match = merged["mp_home_team"].eq(merged["home_abbrev"]) & merged["mp_away_team"].eq(merged["away_abbrev"])
    report = {
        "nhl_games": int(len(games)),
        "matched_games": int(have.sum()),
        "match_rate": float(have.mean()),
        "goal_agreement_rate": float(agree[have].mean()) if have.any() else None,
        "team_abbrev_agreement_rate": float(team_match[have].mean()) if have.any() else None,
        "matched_by_season": {int(s): float(v) for s, v in have.groupby(merged["season"]).mean().items()},
    }
    if have.any() and report["goal_agreement_rate"] < 0.9:
        print(f"  WARNING: MoneyPuck goals agree with NHL scores in only "
              f"{100 * report['goal_agreement_rate']:.1f}% of matched games - check the join.")
    # Old NHL boxscores sometimes lack team shots; fill them from MoneyPuck.
    for side in ("home", "away"):
        fill = have & (merged[f"{side}_shots"] <= 0)
        merged.loc[fill, f"{side}_shots"] = merged.loc[fill, f"mp_{side}_sf_all"]
        report[f"{side}_shots_filled_from_moneypuck"] = int(fill.sum())
    return merged, report


def add_moneypuck(games, refresh=False):
    """Attach MoneyPuck data if enabled and available; returns (games, report)."""
    if not config.USE_MONEYPUCK:
        games = games.copy()
        games["mp_available"] = False
        return games, {"used": False, "reason": "disabled (--no-moneypuck)"}
    path = moneypuck_file(refresh)
    if path is None:
        raise SystemExit("MoneyPuck data unavailable. Use --moneypuck-csv PATH or --no-moneypuck.")
    wide, file_report = load_moneypuck(path)
    merged, merge_report = merge_moneypuck(games, wide)
    print(f"  MoneyPuck matched {merge_report['matched_games']:,} of {len(games):,} games "
          f"({100 * merge_report['match_rate']:.1f}%), goal agreement "
          f"{100 * (merge_report['goal_agreement_rate'] or 0):.1f}%")
    return merged, {"used": True, "file": str(path), **file_report, **merge_report}


# ---------------------------------------------------------------------------
# Validation of the NHL game table

EXPECTED_REGULAR_GAMES = {2012: 720, 2019: 1082, 2020: 868}   # lockout / COVID seasons


def validate_games(games):
    """Schema, missing values, duplicates and season coverage. Raises on fatal problems."""
    required = ["game_id", "season", "game_type", "date", "start_utc", "home_id", "away_id",
                "home_goals", "away_goals", "home_reg_goals", "away_reg_goals", "home_win",
                "last_period", "home_shots", "away_shots", "home_starter", "away_starter"]
    missing_cols = [c for c in required if c not in games]
    if missing_cols:
        raise ValueError(f"Game table is missing columns {missing_cols}")
    report, warnings = {}, []
    skipped = games.attrs.get("skipped", [])
    dup = games.duplicated("game_id", keep="last")
    report["duplicate_games_dropped"] = int(dup.sum())
    games = games[~dup].reset_index(drop=True)
    na = games[required].isna().sum()
    report["missing_values"] = {c: int(n) for c, n in na.items() if n}
    if na.any():
        warnings.append(f"missing values in {list(na[na > 0].index)}; those games are dropped")
        games = games.dropna(subset=required).reset_index(drop=True)
    ties = int((games["home_goals"] == games["away_goals"]).sum())
    if ties:
        warnings.append(f"{ties} games recorded as ties are dropped")
        games = games[games["home_goals"] != games["away_goals"]].reset_index(drop=True)
    bad_reg = games["home_reg_goals"] < 0
    report["negative_regulation_scores"] = int(bad_reg.sum())
    games = games[~bad_reg].reset_index(drop=True)
    report["zero_shot_team_games"] = int(((games["home_shots"] <= 0) | (games["away_shots"] <= 0)).sum())

    coverage = {}
    current = season_of(date.today())
    for season, g in games.groupby("season"):
        reg = int((g["game_type"] == 2).sum())
        expected = EXPECTED_REGULAR_GAMES.get(season, 1312 if season >= 2021 else 1271 if season >= 2017 else 1230)
        coverage[int(season)] = {"regular": reg, "playoffs": int((g["game_type"] == 3).sum()),
                                 "expected_regular": expected}
        if season != current and reg < 0.97 * expected:
            warnings.append(f"season {season}: only {reg} of ~{expected} regular-season games")
    report["coverage"] = coverage
    report["skipped_boxscores"] = skipped[:200]
    report["skipped_boxscores_total"] = len(skipped)
    report["warnings"] = warnings
    report["n_games"] = int(len(games))
    for w in warnings:
        print(f"  WARNING: {w}")
    return games, report


# =============================================================================
# 3. DYNAMIC ELO
# =============================================================================
# Dynamic Elo ratings.
#
# The Elo win probability is a logistic function of the rating gap,
#
#     P(home) = 1 / (1 + exp(-(R_h + H - R_a) / T)),   T = 400 / ln 10,
#
# which is exactly a Fermi-Dirac occupation with "energy" equal to the rating gap
# and "temperature" T. After each game the ratings move by K * (result - P),
# scaled by a margin-of-victory factor. Between seasons ratings relax toward the
# mean (rosters change), like a partial quench back toward equilibrium.
#
# K, the home advantage H and the carry-over fraction are fit by minimizing
# log loss on the training seasons (numerical optimization).

T = 400 / np.log(10)


class Elo:
    def __init__(self, k=8.0, home=35.0, carry=0.7, mean=1500.0):
        self.k, self.home, self.carry, self.mean = k, home, carry, mean
        self.ratings = defaultdict(lambda: mean)
        self.season = defaultdict(lambda: None)

    def _new_season(self, team, season):
        if self.season[team] is not None and self.season[team] != season:
            self.ratings[team] = self.mean + self.carry * (self.ratings[team] - self.mean)
        self.season[team] = season

    def probability(self, home, away, season, neutral=False):
        self._new_season(home, season)
        self._new_season(away, season)
        gap = self.ratings[home] + (0.0 if neutral else self.home) - self.ratings[away]
        return 1.0 / (1.0 + np.exp(-gap / T))

    def update(self, home, away, season, home_goals, away_goals, neutral=False):
        p = self.probability(home, away, season, neutral)
        result = float(home_goals > away_goals)
        margin = abs(home_goals - away_goals)
        change = self.k * np.log1p(margin) * (result - p) / np.log(2)  # =K for 1-goal games
        self.ratings[home] += change
        self.ratings[away] -= change
        return p


def run_elo(games, k, home, carry):
    """Pre-game Elo probabilities and rating gaps for every game, in order."""
    elo = Elo(k, home, carry)
    probs, gaps = np.empty(len(games)), np.empty(len(games))
    for i, g in enumerate(games.itertuples(index=False)):
        probs[i] = elo.update(g.home_id, g.away_id, g.season,
                              g.home_goals, g.away_goals, g.neutral)
        gaps[i] = T * np.log(probs[i] / (1 - probs[i]))
    return probs, gaps, elo


def fit_elo(games, train_mask):
    """Minimize training log loss over (K, H, carry) with Nelder-Mead."""
    y = games["home_win"].to_numpy()

    def loss(params):
        k, home, carry = params
        if k <= 0 or not 0 <= carry <= 1:
            return 1e9
        p, _, _ = run_elo(games, k, home, carry)
        p = np.clip(p[train_mask], 1e-9, 1 - 1e-9)
        yt = y[train_mask]
        return -np.mean(yt * np.log(p) + (1 - yt) * np.log(1 - p))

    result = minimize(loss, x0=[8.0, 35.0, 0.7], method="Nelder-Mead",
                      options={"xatol": 0.05, "fatol": 1e-6, "maxiter": 200})
    k, home, carry = result.x
    return {"k": float(k), "home": float(home), "carry": float(carry),
            "train_log_loss": float(result.fun)}


# =============================================================================
# 4. LEAKAGE-SAFE PREGAME FEATURES
# =============================================================================
# Leakage-safe pregame features from one chronological pass over the games.
#
# For every game the feature row is built *before* that game's result is added
# to any running total. Upcoming games (the "slate") get rows from the final
# state without ever being added.
#
# Positive values always mean an advantage for the home team.

BOX_FEATURES = [
    "home_field",
    "goalie_sv_advantage",
    "goals_for_advantage",
    "goals_against_advantage",
    "shot_share_advantage",
    "power_play_advantage",
    "discipline_advantage",
    "recent_form_advantage",
    "home_record_advantage",
    "rest_advantage",
    "back_to_back_advantage",
    "travel_advantage",
    "timezone_advantage",
]
PHYSICS_FEATURES = ["elo_gap", "poisson_xg_diff"]
# Advanced statistics from MoneyPuck.com (season-to-date unless noted)
MP_FEATURES = [
    "xg_share_advantage",            # expected-goals share, all situations
    "xg_share_recent_advantage",     # same, exponentially weighted (10-game half-life)
    "corsi_advantage",               # 5-on-5 shot-attempt share
    "fenwick_advantage",             # 5-on-5 unblocked shot-attempt share
    "high_danger_advantage",         # high-danger shot share
    "special_teams_xg_advantage",    # PP xGF/60 minus PK xGA/60
    "shooting_pct_advantage",        # finishing (goals / shots on goal)
    "goalie_gsax_advantage",         # projected goalie's goals saved above expected / game
]
ALL_FEATURES = BOX_FEATURES + PHYSICS_FEATURES + MP_FEATURES
EWMA_ALPHA = 1 - 2 ** (-1 / 10)      # 10-game half-life
GSAX_PRIOR_GAMES = 15                # shrinkage of goalie GSAx toward 0


def distance_miles(p1, p2):
    if p1 is None or p2 is None:
        return 0.0
    lat1, lon1, lat2, lon2 = map(np.radians, (*p1, *p2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return float(2 * 3958.8 * np.arcsin(np.sqrt(a)))


def timezone_shift(p1, p2):
    """Approximate time-zone change in hours from the longitude difference."""
    if p1 is None or p2 is None:
        return 0.0
    return abs(p1[1] - p2[1]) / 15.0


def new_team():
    return {"games": 0, "gf": 0, "ga": 0, "sf": 0, "sa": 0, "ppg": 0, "pim": 0,
            "recent": deque(maxlen=config.RECENT_GAMES),
            "goalies": deque(maxlen=config.RECENT_GAMES),
            "home_games": 0, "home_wins": 0,
            # MoneyPuck accumulators (only games with MoneyPuck data count)
            "mp_games": 0, "xgf": 0.0, "xga": 0.0, "mp_gf": 0.0, "mp_sf": 0.0,
            "hdf": 0.0, "hda": 0.0, "cf": 0.0, "ca": 0.0, "ff": 0.0, "fa": 0.0,
            "pp_xgf": 0.0, "pp_toi": 0.0, "pk_xga": 0.0, "pk_toi": 0.0, "xg_ewma": 0.5}


class League:
    def __init__(self, elo_params):
        self.teams = defaultdict(new_team)           # reset every season
        self.season_of_team = {}
        self.last_date = {}
        self.last_location = {}
        self.goalies = defaultdict(lambda: [0, 0])  # saves, shots (all seasons)
        self.goalie_gsax = defaultdict(lambda: [0.0, 0])  # sum(xGA - GA), games (MoneyPuck)
        self.league = {"saves": 0, "shots": 0, "goals": 0, "team_games": 0}
        self.elo = Elo(**elo_params)

    def team(self, team_id, season):
        if self.season_of_team.get(team_id) != season:
            self.teams[team_id] = new_team()
            self.season_of_team[team_id] = season
        return self.teams[team_id]

    def league_sv(self):
        return self.league["saves"] / self.league["shots"] if self.league["shots"] else 0.903

    def goalie_sv(self, goalie_id):
        lg = self.league_sv()
        saves, shots = self.goalies[goalie_id] if goalie_id is not None else (0, 0)
        k = config.GOALIE_PRIOR_SHOTS
        return (saves + k * lg) / (shots + k)

    @staticmethod
    def projected_goalie(team):
        if not team["goalies"]:
            return None
        counts = Counter(team["goalies"])
        best = max(counts.values())
        for gid in reversed(team["goalies"]):
            if counts[gid] == best:
                return gid

    def row(self, g):
        day = date.fromisoformat(g["date"])
        location = None if g["neutral"] else config.ARENAS.get(g["home_abbrev"])
        h = self.team(g["home_id"], g["season"])
        a = self.team(g["away_id"], g["season"])
        lg_gpg = self.league["goals"] / self.league["team_games"] if self.league["team_games"] else 3.0

        def pg(t, key, default):
            return t[key] / t["games"] if t["games"] else default

        def share(t):
            tot = t["sf"] + t["sa"]
            return t["sf"] / tot if tot else 0.5

        def rest(team_id):
            last = self.last_date.get(team_id)
            return (day - last).days - 1 if last else 3

        hg, ag = self.projected_goalie(h), self.projected_goalie(a)
        h_sv, a_sv = self.goalie_sv(hg), self.goalie_sv(ag)
        h_rest, a_rest = rest(g["home_id"]), rest(g["away_id"])
        h_loc, a_loc = self.last_location.get(g["home_id"]), self.last_location.get(g["away_id"])
        p_elo = self.elo.probability(g["home_id"], g["away_id"], g["season"], g["neutral"])

        def ratio(t, a_key, b_key, default=0.5):
            tot = t[a_key] + t[b_key]
            return t[a_key] / tot if tot > 0 else default

        def special(t):  # net special-teams expected goals per 60 minutes (iceTime is seconds)
            pp = t["pp_xgf"] / t["pp_toi"] * 3600 if t["pp_toi"] > 0 else 6.5
            pk = t["pk_xga"] / t["pk_toi"] * 3600 if t["pk_toi"] > 0 else 6.5
            return pp - pk

        def gsax(goalie_id):
            s, n = self.goalie_gsax[goalie_id] if goalie_id is not None else (0.0, 0)
            return s / (n + GSAX_PRIOR_GAMES)

        mp = {
            "xg_share_advantage": ratio(h, "xgf", "xga") - ratio(a, "xgf", "xga"),
            "xg_share_recent_advantage": h["xg_ewma"] - a["xg_ewma"],
            "corsi_advantage": ratio(h, "cf", "ca") - ratio(a, "cf", "ca"),
            "fenwick_advantage": ratio(h, "ff", "fa") - ratio(a, "ff", "fa"),
            "high_danger_advantage": ratio(h, "hdf", "hda") - ratio(a, "hdf", "hda"),
            "special_teams_xg_advantage": special(h) - special(a),
            "shooting_pct_advantage": 100 * ((h["mp_gf"] / h["mp_sf"] if h["mp_sf"] else 0.09)
                                             - (a["mp_gf"] / a["mp_sf"] if a["mp_sf"] else 0.09)),
            "goalie_gsax_advantage": gsax(hg) - gsax(ag),
        }

        return {
            **mp,
            "home_field": 0.0 if g["neutral"] else 1.0,
            "goalie_sv_advantage": 100 * (h_sv - a_sv),
            "goals_for_advantage": pg(h, "gf", lg_gpg) - pg(a, "gf", lg_gpg),
            "goals_against_advantage": pg(a, "ga", lg_gpg) - pg(h, "ga", lg_gpg),
            "shot_share_advantage": share(h) - share(a),
            "power_play_advantage": pg(h, "ppg", 0.6) - pg(a, "ppg", 0.6),
            "discipline_advantage": pg(a, "pim", 8.0) - pg(h, "pim", 8.0),
            "recent_form_advantage": (np.mean(h["recent"]) if h["recent"] else 0.0)
                                     - (np.mean(a["recent"]) if a["recent"] else 0.0),
            "home_record_advantage": (h["home_wins"] / h["home_games"] if h["home_games"] else 0.54) - 0.5,
            "rest_advantage": float(np.clip(h_rest, 0, 5) - np.clip(a_rest, 0, 5)),
            "back_to_back_advantage": float(a_rest == 0) - float(h_rest == 0),
            "travel_advantage": (distance_miles(a_loc, location) - distance_miles(h_loc, location)) / 1000,
            "timezone_advantage": timezone_shift(a_loc, location) - timezone_shift(h_loc, location),
            "elo_home_prob": p_elo,
            "elo_gap": T * np.log(p_elo / (1 - p_elo)),
            "home_goalie_sv": h_sv,
            "away_goalie_sv": a_sv,
            "league_sv": self.league_sv(),
            "home_games_before": h["games"],
            "away_games_before": a["games"],
        }

    def _update_moneypuck(self, t, g, side):
        def v(name):
            x = g.get(f"mp_{side}_{name}")
            return 0.0 if x is None or pd.isna(x) else float(x)

        t["mp_games"] += 1
        xgf, xga = v("xgf_all"), v("xga_all")
        t["xgf"] += xgf
        t["xga"] += xga
        t["mp_gf"] += v("gf_all")
        t["mp_sf"] += v("sf_all")
        t["hdf"] += v("hdf_all")
        t["hda"] += v("hda_all")
        t["cf"] += v("cf_5on5")
        t["ca"] += v("ca_5on5")
        t["ff"] += v("ff_5on5")
        t["fa"] += v("fa_5on5")
        t["pp_xgf"] += v("xgf_5on4")
        t["pp_toi"] += v("toi_5on4")
        t["pk_xga"] += v("xga_4on5")
        t["pk_toi"] += v("toi_4on5")
        if xgf + xga > 0:
            t["xg_ewma"] += EWMA_ALPHA * (xgf / (xgf + xga) - t["xg_ewma"])
        # Goals saved above expected, credited to the starting goalie.
        gs = self.goalie_gsax[g[f"{side}_starter"]]
        gs[0] += xga - v("ga_all")
        gs[1] += 1

    def update(self, g):
        day = date.fromisoformat(g["date"])
        location = None if g["neutral"] else config.ARENAS.get(g["home_abbrev"])
        for side, other in [("home", "away"), ("away", "home")]:
            t = self.team(g[f"{side}_id"], g["season"])
            t["games"] += 1
            t["gf"] += g[f"{side}_goals"]
            t["ga"] += g[f"{other}_goals"]
            t["sf"] += g[f"{side}_shots"]
            t["sa"] += g[f"{other}_shots"]
            t["ppg"] += g[f"{side}_pp_goals"]
            t["pim"] += g[f"{side}_pim"]
            t["recent"].append(g[f"{side}_goals"] - g[f"{other}_goals"])
            t["goalies"].append(g[f"{side}_starter"])
            self.last_date[g[f"{side}_id"]] = day
            self.last_location[g[f"{side}_id"]] = location
            # A team's goalies face the *other* team's shots.
            gl = self.goalies[g[f"{side}_starter"]]
            gl[0] += g[f"{side}_saves"]
            gl[1] += g[f"{side}_shots_against"]
            self.league["saves"] += g[f"{side}_saves"]
            self.league["shots"] += g[f"{side}_shots_against"]
            if g.get("mp_available"):
                self._update_moneypuck(t, g, side)
        h = self.team(g["home_id"], g["season"])
        h["home_games"] += 1
        h["home_wins"] += g["home_win"]
        self.league["goals"] += g["home_goals"] + g["away_goals"]
        self.league["team_games"] += 2
        self.elo.update(g["home_id"], g["away_id"], g["season"],
                        g["home_goals"], g["away_goals"], g["neutral"])


def build_features(games, elo_params, slate=None):
    """Return (game features aligned with `games`, slate features, final League)."""
    league = League(elo_params)
    rows = []
    for g in games.to_dict("records"):
        rows.append(league.row(g))
        league.update(g)
    features = pd.DataFrame(rows, index=games.index)

    slate_features = None
    if slate is not None and len(slate):
        slate_features = pd.DataFrame([league.row(g) for g in slate.to_dict("records")],
                                      index=slate.index)
    return features, slate_features, league


# =============================================================================
# 5. BAYESIAN POISSON SCORING MODEL
# =============================================================================
# Time-decayed Poisson scoring model fit by maximum a posteriori estimation.
#
# Regulation goals for each side are modeled as independent Poisson counts:
#
#     log lambda_home = mu + eta + a_home - d_away + log g_away
#     log lambda_away = mu       + a_away - d_home + log g_home
#
#   mu      league scoring level          eta  home-ice advantage
#   a_i     attack strength of team i     d_i  defensive strength of team i
#   g_j     goalie factor (1 - sv_j) / (1 - sv_league) of the opposing projected
#           starter, entered as a fixed offset (so a backup goalie changes the rate)
#
# Old games are down-weighted by w = exp(-ln 2 * age / half_life), and a Gaussian
# prior a, d ~ N(0, sigma^2) regularizes the fit (Bayesian MAP). The negative log
# posterior and its analytic gradient are minimized with L-BFGS.
#
# Refitting every few days and only on earlier games gives a walk-forward,
# leakage-free prediction for every game.

MAX_GOALS = 15
OT_MINUTES = 5.0


def goalie_offset(sv, league_sv):
    return np.log((1 - np.asarray(sv)) / (1 - np.asarray(league_sv)))


class PoissonModel:
    def __init__(self, team_ids, half_life=90.0, sigma=0.15, max_age_days=730):
        self.index = {t: i for i, t in enumerate(sorted(team_ids))}
        self.n = len(self.index)
        self.half_life, self.sigma, self.max_age = half_life, sigma, max_age_days
        self.params = np.zeros(2 + 2 * self.n)
        self.params[0] = np.log(3.0)

    # -- design ------------------------------------------------------------
    def _arrays(self, df):
        hi = df["home_id"].map(self.index).to_numpy()
        ai = df["away_id"].map(self.index).to_numpy()
        home = 1.0 - df["neutral"].to_numpy(dtype=float)
        off_h = goalie_offset(df["away_goalie_sv"], df["league_sv"])  # away goalie vs home shots
        off_a = goalie_offset(df["home_goalie_sv"], df["league_sv"])
        return hi, ai, home, off_h, off_a

    def rates(self, df):
        p = self.params
        mu, eta, att, dfn = p[0], p[1], p[2:2 + self.n], p[2 + self.n:]
        hi, ai, home, off_h, off_a = self._arrays(df)
        lam_h = np.exp(mu + eta * home + att[hi] - dfn[ai] + off_h)
        lam_a = np.exp(mu + att[ai] - dfn[hi] + off_a)
        return lam_h, lam_a

    # -- fitting -----------------------------------------------------------
    def fit(self, past, as_of):
        """Fit on games in `past` (all strictly before `as_of`)."""
        age = (np.datetime64(as_of) - past["date"].to_numpy(dtype="datetime64[D]")).astype(float)
        keep = age <= self.max_age
        past, age = past.loc[keep], age[keep]
        if len(past) < 50:
            return self
        w = np.exp(-np.log(2) * age / self.half_life)
        hi, ai, home, off_h, off_a = self._arrays(past)
        yh = past["home_reg_goals"].to_numpy(float)
        ya = past["away_reg_goals"].to_numpy(float)
        n, inv_var = self.n, 1.0 / self.sigma ** 2

        def objective(p):
            mu, eta, att, dfn = p[0], p[1], p[2:2 + n], p[2 + n:]
            lh = np.exp(mu + eta * home + att[hi] - dfn[ai] + off_h)
            la = np.exp(mu + att[ai] - dfn[hi] + off_a)
            nll = np.sum(w * (lh - yh * np.log(lh) + la - ya * np.log(la)))
            nll += 0.5 * inv_var * (att @ att + dfn @ dfn)
            rh, ra = w * (lh - yh), w * (la - ya)          # d nll / d log(lambda)
            grad = np.empty_like(p)
            grad[0] = rh.sum() + ra.sum()
            grad[1] = (rh * home).sum()
            g_att = np.bincount(hi, rh, n) + np.bincount(ai, ra, n)
            g_def = -np.bincount(ai, rh, n) - np.bincount(hi, ra, n)
            grad[2:2 + n] = g_att + inv_var * att
            grad[2 + n:] = g_def + inv_var * dfn
            return nll, grad

        result = minimize(objective, self.params, jac=True, method="L-BFGS-B")
        self.params = result.x
        return self

    def strengths(self):
        inv = {i: t for t, i in self.index.items()}
        return {inv[i]: (self.params[2 + i], self.params[2 + self.n + i]) for i in range(self.n)}


def walk_forward(games, features, half_life, sigma, refit_days=7, start=None):
    """Pre-game (lambda_home, lambda_away) for every game, refit every `refit_days`.

    `games` and `features` are aligned DataFrames sorted by time. Only games
    strictly before each refit date are used for that fit.
    """
    df = games.join(features[["home_goalie_sv", "away_goalie_sv", "league_sv"]])
    df["date"] = df["date"].astype("datetime64[ns]")
    model = PoissonModel(set(df["home_id"]) | set(df["away_id"]), half_life, sigma)
    lam_h = np.full(len(df), np.nan)
    lam_a = np.full(len(df), np.nan)

    dates = df["date"].dt.date.to_numpy()
    first = start or dates[0]
    refit = first
    while refit <= dates[-1]:
        window_end = refit + timedelta(days=refit_days)
        mask = (dates >= refit) & (dates < window_end)
        if mask.any():
            model.fit(df.loc[dates < refit], refit)
            lh, la = model.rates(df.loc[mask])
            lam_h[mask], lam_a[mask] = lh, la
        refit = window_end
    return lam_h, lam_a, model


# ---------------------------------------------------------------------------
# Closed-form win probability from the Poisson model (no game dynamics)

def analytic_probability(lam_h, lam_a, game_type, ot_factor, so_home=0.5):
    """P(home win) with independent Poisson regulation goals, then OT/shootout."""
    lam_h, lam_a = np.atleast_1d(lam_h), np.atleast_1d(lam_a)
    k = np.arange(MAX_GOALS + 1)
    ph = poisson_dist.pmf(k[None, :], lam_h[:, None])
    pa = poisson_dist.pmf(k[None, :], lam_a[:, None])
    joint = ph[:, :, None] * pa[:, None, :]                    # [game, home, away]
    win = np.tril(np.ones((MAX_GOALS + 1,) * 2), -1)[None]     # home > away
    p_reg_win = (joint * win).sum(axis=(1, 2))
    p_tie = np.einsum("gii->g", joint)

    share = lam_h / (lam_h + lam_a)
    rate = (lam_h + lam_a) / 60.0 * ot_factor
    p_ot_goal = 1 - np.exp(-rate * OT_MINUTES)
    regular = np.asarray(game_type) == 2
    p_ot_home = np.where(regular, p_ot_goal * share + (1 - p_ot_goal) * so_home, share)
    return p_reg_win + p_tie * p_ot_home, p_tie


def tune_poisson(games, features, val_mask, grid_half_life=(45, 90, 180, 365), grid_sigma=(0.05, 0.1, 0.2)):
    """Choose (half_life, sigma) by validation log-likelihood of regulation goals."""
    val_dates = games.loc[val_mask, "date"]
    start = date.fromisoformat(val_dates.iloc[0])
    end = date.fromisoformat(val_dates.iloc[-1])
    sub = games["date"].map(date.fromisoformat) <= end
    g, f = games.loc[sub], features.loc[sub]
    results = []
    for hl in grid_half_life:
        for s in grid_sigma:
            lh, la, _ = walk_forward(g, f, hl, s, start=start)
            m = val_mask[sub.to_numpy()]
            ll = (poisson_dist.logpmf(g.loc[m, "home_reg_goals"], lh[m]).sum()
                  + poisson_dist.logpmf(g.loc[m, "away_reg_goals"], la[m]).sum()) / m.sum()
            results.append({"half_life": hl, "sigma": s, "val_loglik_per_game": ll})
            print(f"    half-life {hl:>3} d, sigma {s:.2f}: log-lik/game {ll:.4f}")
    best = max(results, key=lambda r: r["val_loglik_per_game"])
    return best, results


# =============================================================================
# 6. MONTE CARLO GAME ENGINE
# =============================================================================
# Monte Carlo hockey game engine.
#
# A game is a time-inhomogeneous, state-dependent pair of Poisson processes.
# The state is (time, home score, away score). In each time step dt each team
# scores with probability 1 - exp(-r dt), where the rate r depends on the state:
#
#   * Base rates  r = lambda / 60 per minute, from the fitted Poisson model.
#   * Score effects: the trailing team pushes (rate x (1 + s)), the leader sits
#     back (x (1 - s)).
#   * Pulled goalie: in the last `pull_minutes`, a team trailing by 1 or 2 pulls
#     its goalie. Its rate is multiplied by `en_boost` and the leader gains an
#     extra empty-net rate `en_rate` per minute.
#
# Because the rates depend on the score, this is a Markov chain on the score
# lattice rather than two independent Poisson counts, and it produces the
# observed excess of 2-goal wins (empty-netters) and of tied regulation games.
#
# Ties go to overtime:
#   * Regular season: 5 minutes of 3-on-3 (rates x `ot_factor`), first goal wins;
#     the time to the first goal is exponential with rate r_h + r_a, and the home
#     team scores first with probability r_h / (r_h + r_a). Then a shootout: 3
#     rounds, then sudden death, each attempt scoring with probability `so_p`.
#   * Playoffs: sudden-death 5-on-5 until someone scores.
#
# Three interchangeable implementations of the regulation simulation:
# pure Python loops, vectorized NumPy, and JIT-compiled JAX.

MAX_SCORE = 10  # score matrix is capped here (anything above goes in the last bin)


@dataclass
class EngineParams:
    score_effect: float = 0.10
    pull_minutes: float = 2.0
    en_boost: float = 1.8
    en_rate: float = 0.45
    ot_factor: float = 1.8
    so_p: float = 0.32
    rate_scale: float = 1.0
    dt: float = config.MC_DT

    def as_dict(self):
        return asdict(self)


# ---------------------------------------------------------------------------
# Regulation: three implementations

def regulation_python(lam_h, lam_a, n, prm, seed=0):
    """Reference implementation: one game, one time step at a time."""
    rng = random.Random(seed)
    steps = int(round(60 / prm.dt))
    pull_start = 60 - prm.pull_minutes
    out_h, out_a = [0] * n, [0] * n
    rh0, ra0 = prm.rate_scale * lam_h / 60, prm.rate_scale * lam_a / 60
    for s in range(n):
        h = a = 0
        for step in range(steps):
            t = step * prm.dt
            rh, ra = rh0, ra0
            diff = h - a
            if diff > 0:
                rh, ra = rh * (1 - prm.score_effect), ra * (1 + prm.score_effect)
            elif diff < 0:
                rh, ra = rh * (1 + prm.score_effect), ra * (1 - prm.score_effect)
            if t >= pull_start:
                if -2 <= diff <= -1:
                    rh, ra = rh * prm.en_boost, ra + prm.en_rate
                elif 1 <= diff <= 2:
                    ra, rh = ra * prm.en_boost, rh + prm.en_rate
            if rng.random() < 1 - math.exp(-rh * prm.dt):
                h += 1
            if rng.random() < 1 - math.exp(-ra * prm.dt):
                a += 1
        out_h[s], out_a[s] = h, a
    return np.array(out_h), np.array(out_a)


def regulation_numpy(lam_h, lam_a, n, prm, seed=0):
    """Vectorized over games (rows) and simulations (columns)."""
    rng = np.random.default_rng(seed)
    lam_h = np.atleast_1d(np.asarray(lam_h, float))[:, None]
    lam_a = np.atleast_1d(np.asarray(lam_a, float))[:, None]
    g = lam_h.shape[0]
    h = np.zeros((g, n), np.int16)
    a = np.zeros((g, n), np.int16)
    rh0, ra0 = prm.rate_scale * lam_h / 60, prm.rate_scale * lam_a / 60
    s, dt = prm.score_effect, prm.dt
    steps = int(round(60 / dt))
    pull_start = 60 - prm.pull_minutes
    for step in range(steps):
        diff = h - a
        lead_h, lead_a = diff > 0, diff < 0
        mh = np.where(lead_h, 1 - s, np.where(lead_a, 1 + s, 1.0))
        ma = np.where(lead_a, 1 - s, np.where(lead_h, 1 + s, 1.0))
        rh, ra = rh0 * mh, ra0 * ma
        if step * dt >= pull_start:
            h_pulls = (diff <= -1) & (diff >= -2)
            a_pulls = (diff >= 1) & (diff <= 2)
            rh = np.where(h_pulls, rh * prm.en_boost, np.where(a_pulls, rh + prm.en_rate, rh))
            ra = np.where(a_pulls, ra * prm.en_boost, np.where(h_pulls, ra + prm.en_rate, ra))
        u = rng.random((2, g, n))
        h += u[0] < -np.expm1(-rh * dt)
        a += u[1] < -np.expm1(-ra * dt)
    return h, a


_JAX_CACHE = {}


def regulation_jax(lam_h, lam_a, n, prm, seed=0):
    """Same algorithm, compiled with jax.jit and a lax.scan over time steps."""
    import jax
    import jax.numpy as jnp

    key_params = (n, prm.dt, prm.pull_minutes)
    if key_params not in _JAX_CACHE:
        steps = int(round(60 / prm.dt))
        pull_step = int(math.ceil((60 - prm.pull_minutes) / prm.dt - 1e-9))

        @jax.jit
        def run(lam_h, lam_a, key, s, en_boost, en_rate, scale):
            g = lam_h.shape[0]
            rh0 = (scale * lam_h / 60)[:, None]
            ra0 = (scale * lam_a / 60)[:, None]

            def step(carry, inputs):
                h, a = carry
                i, k = inputs
                diff = h - a
                lead_h, lead_a = diff > 0, diff < 0
                mh = jnp.where(lead_h, 1 - s, jnp.where(lead_a, 1 + s, 1.0))
                ma = jnp.where(lead_a, 1 - s, jnp.where(lead_h, 1 + s, 1.0))
                rh, ra = rh0 * mh, ra0 * ma
                late = i >= pull_step
                h_pulls = late & (diff <= -1) & (diff >= -2)
                a_pulls = late & (diff >= 1) & (diff <= 2)
                rh2 = jnp.where(h_pulls, rh * en_boost, jnp.where(a_pulls, rh + en_rate, rh))
                ra2 = jnp.where(a_pulls, ra * en_boost, jnp.where(h_pulls, ra + en_rate, ra))
                u = jax.random.uniform(k, (2, g, n))
                h = h + (u[0] < -jnp.expm1(-rh2 * prm.dt)).astype(jnp.int16)
                a = a + (u[1] < -jnp.expm1(-ra2 * prm.dt)).astype(jnp.int16)
                return (h, a), None

            keys = jax.random.split(key, steps)
            init = (jnp.zeros((g, n), jnp.int16), jnp.zeros((g, n), jnp.int16))
            (h, a), _ = jax.lax.scan(step, init, (jnp.arange(steps), keys))
            return h, a

        _JAX_CACHE[key_params] = run

    run = _JAX_CACHE[key_params]
    lam_h = jnp.atleast_1d(jnp.asarray(lam_h, jnp.float32))
    lam_a = jnp.atleast_1d(jnp.asarray(lam_a, jnp.float32))
    h, a = run(lam_h, lam_a, jax.random.PRNGKey(seed), prm.score_effect,
               prm.en_boost, prm.en_rate, prm.rate_scale)
    h.block_until_ready()
    return np.asarray(h), np.asarray(a)


BACKENDS = {"python": regulation_python, "numpy": regulation_numpy, "jax": regulation_jax}


# ---------------------------------------------------------------------------
# Overtime and shootout (shared, vectorized)

def resolve_ties(h, a, lam_h, lam_a, game_type, prm, seed=1):
    """Return final (home, away) scores and boolean masks for OT and shootout."""
    rng = np.random.default_rng(seed)
    lam_h = np.atleast_1d(np.asarray(lam_h, float))[:, None]
    lam_a = np.atleast_1d(np.asarray(lam_a, float))[:, None]
    regular = (np.atleast_1d(np.asarray(game_type)) == 2)[:, None]
    tie = h == a
    h, a = h.astype(np.int16).copy(), a.astype(np.int16).copy()

    factor = np.where(regular, prm.ot_factor, 1.0)
    rh = prm.rate_scale * lam_h / 60 * factor
    ra = prm.rate_scale * lam_a / 60 * factor
    t_goal = rng.exponential(1.0, h.shape) / (rh + ra)
    home_first = rng.random(h.shape) < rh / (rh + ra)
    goal_in_ot = tie & (~regular | (t_goal < 5.0))
    h += goal_in_ot & home_first
    a += goal_in_ot & ~home_first

    shootout = tie & ~goal_in_ot
    if shootout.any():
        idx = np.nonzero(shootout)
        m = len(idx[0])
        sh = (rng.random((m, 3)) < prm.so_p).sum(1)
        sa = (rng.random((m, 3)) < prm.so_p).sum(1)
        undecided = sh == sa
        while undecided.any():
            k = undecided.sum()
            xh = rng.random(k) < prm.so_p
            xa = rng.random(k) < prm.so_p
            sh[undecided] += xh
            sa[undecided] += xa
            undecided[undecided] = xh == xa
        home_so = sh > sa
        h[idx] += home_so
        a[idx] += ~home_so
    return h, a, tie, shootout


def simulate(lam_h, lam_a, game_type, n, prm, backend="numpy", seed=0, chunk=200,
             return_matrix=False):
    """Simulate n games for each (lambda_h, lambda_a). Returns a dict of arrays."""
    lam_h = np.atleast_1d(np.asarray(lam_h, float))
    lam_a = np.atleast_1d(np.asarray(lam_a, float))
    game_type = np.broadcast_to(np.atleast_1d(game_type), lam_h.shape)
    out = {k: np.empty(len(lam_h)) for k in
           ["p_home_win", "p_overtime", "p_shootout", "exp_home", "exp_away", "exp_total"]}
    matrices = []
    regulation = BACKENDS[backend]
    for start in range(0, len(lam_h), chunk):
        sl = slice(start, start + chunk)
        if backend == "python":
            pairs = [regulation(lh, la, n, prm, seed + start + i)
                     for i, (lh, la) in enumerate(zip(lam_h[sl], lam_a[sl]))]
            h = np.stack([p[0] for p in pairs]); a = np.stack([p[1] for p in pairs])
        else:
            h, a = regulation(lam_h[sl], lam_a[sl], n, prm, seed + start)
        h, a, ot, so = resolve_ties(h, a, lam_h[sl], lam_a[sl], game_type[sl], prm, seed + start + 1)
        out["p_home_win"][sl] = (h > a).mean(1)
        out["p_overtime"][sl] = ot.mean(1)
        out["p_shootout"][sl] = so.mean(1)
        out["exp_home"][sl] = h.mean(1)
        out["exp_away"][sl] = a.mean(1)
        out["exp_total"][sl] = (h + a).mean(1)
        if return_matrix:
            hc, ac = np.minimum(h, MAX_SCORE), np.minimum(a, MAX_SCORE)
            for row in range(h.shape[0]):
                m = np.zeros((MAX_SCORE + 1, MAX_SCORE + 1))
                np.add.at(m, (hc[row], ac[row]), 1)
                matrices.append(m / n)
    if return_matrix:
        out["score_matrix"] = np.stack(matrices)
    return out


# ---------------------------------------------------------------------------
# Calibrating the engine's dynamics to observed hockey

def margin_histogram(h, a, lo=-4, hi=4):
    d = np.clip(np.asarray(h) - np.asarray(a), lo, hi)
    return np.bincount((d - lo).ravel(), minlength=hi - lo + 1) / d.size


def calibrate(lam_h, lam_a, reg_home, reg_away, game_type, last_period, seed=0,
              n=200, max_games=1500):
    """Fit the dynamic parameters to observed regulation outcomes.

    * ot_factor: closed form from the fraction of regular-season overtimes
      that end before the shootout, 1 - exp(-5 R) = f.
    * score_effect, en_rate: grid search minimizing chi^2 between simulated
      and observed regulation goal-margin distributions (this is where
      empty-net goals and late-game dynamics show up).
    * rate_scale: rescales base rates so mean simulated goals match the data.
    """
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(lam_h), size=min(max_games, len(lam_h)), replace=False)
    lh, la = np.asarray(lam_h)[idx], np.asarray(lam_a)[idx]
    obs = margin_histogram(np.asarray(reg_home)[idx], np.asarray(reg_away)[idx])
    obs_total = (np.asarray(reg_home)[idx] + np.asarray(reg_away)[idx]).mean()

    lp = np.asarray(last_period)
    gt = np.asarray(game_type)
    reg_season_ot = (gt == 2) & np.isin(lp, ["OT", "SO"])
    f = np.mean(lp[reg_season_ot] == "OT") if reg_season_ot.any() else 0.6
    mean_rate = np.mean((np.asarray(lam_h) + np.asarray(lam_a)) / 60)
    ot_factor = float(-np.log(1 - f) / 5 / mean_rate)

    best, grid = None, []
    for s in [0.0, 0.05, 0.10, 0.15, 0.20]:
        for en in [0.0, 0.25, 0.45, 0.65, 0.85]:
            prm = EngineParams(score_effect=s, en_rate=en, ot_factor=ot_factor)
            h, a = regulation_numpy(lh, la, n, prm, seed)
            prm.rate_scale = obs_total / (h + a).mean()
            h, a = regulation_numpy(lh, la, n, prm, seed + 1)
            sim = margin_histogram(h, a)
            chi2 = float(len(idx) * np.sum((sim - obs) ** 2 / np.maximum(sim, 1e-6)))
            grid.append({"score_effect": s, "en_rate": en, "rate_scale": prm.rate_scale, "chi2": chi2})
            if best is None or chi2 < best[0]:
                best = (chi2, prm)
    return best[1], {"ot_fraction_before_shootout": float(f), "grid": grid,
                     "observed_margin_hist": obs.tolist()}


# =============================================================================
# 7. MACHINE LEARNING, METRICS AND ENSEMBLE
# =============================================================================
# Machine-learning models, the ensemble, and evaluation metrics.

EPS = 1e-9


def make_models(use_mp=True):
    """name -> (estimator factory, feature list).

    With MoneyPuck data the full feature set adds advanced statistics, and an
    extra "no MoneyPuck" logistic model measures what they contribute (ablation).
    """
    seed = config.RANDOM_SEED
    full = BOX_FEATURES + PHYSICS_FEATURES + (MP_FEATURES if use_mp else [])
    models = {
        "Logistic (box score only)": (
            lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000)),
            BOX_FEATURES),
    }
    if use_mp:
        models["Logistic (no MoneyPuck)"] = (
            lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000)),
            BOX_FEATURES + PHYSICS_FEATURES)
    return models | {
        "Logistic regression": (
            lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000)),
            full),
        "Neural network": (
            lambda: make_pipeline(StandardScaler(), MLPClassifier(
                hidden_layer_sizes=(16, 8), alpha=3.0, learning_rate_init=1e-3,
                max_iter=2000, early_stopping=True, validation_fraction=0.15,
                n_iter_no_change=30, random_state=seed)),
            full),
        "Gradient boosting": (
            lambda: HistGradientBoostingClassifier(
                max_depth=3, learning_rate=0.03, max_iter=300, l2_regularization=1.0,
                min_samples_leaf=80, early_stopping=True, random_state=seed),
            full),
    }


# ---------------------------------------------------------------------------
# Metrics

def log_loss(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(y, p):
    return float(np.mean((p - y) ** 2))


def ece(y, p, bins=10):
    """Expected calibration error: mean |observed - predicted| over probability bins."""
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = which == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {
        "accuracy": float(np.mean((p >= 0.5) == y)),
        "log_loss": log_loss(y, p),
        "brier": brier(y, p),
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else np.nan,
        "ece": ece(y, p),
    }


def bootstrap(y, probs, baseline, n=2000, seed=0):
    """95% intervals for each model's log loss and its improvement over baseline."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float)
    idx = rng.integers(0, len(y), size=(n, len(y)))
    yb = y[idx]

    def ll(p):
        pb = np.clip(np.asarray(p)[idx], EPS, 1 - EPS)
        return -np.mean(yb * np.log(pb) + (1 - yb) * np.log(1 - pb), axis=1)

    base = ll(probs[baseline])
    rows = []
    for name, p in probs.items():
        l = ll(p)
        acc = np.mean((np.asarray(p)[idx] >= 0.5) == yb, axis=1)
        rows.append({
            "model": name,
            "log_loss_lo": np.percentile(l, 2.5), "log_loss_hi": np.percentile(l, 97.5),
            "gain_vs_baseline": float(np.mean(base - l)),
            "gain_lo": np.percentile(base - l, 2.5), "gain_hi": np.percentile(base - l, 97.5),
            "accuracy_lo": np.percentile(acc, 2.5), "accuracy_hi": np.percentile(acc, 97.5),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Ensemble on the probability simplex

def _blend(w, P):
    return np.clip(P @ w, EPS, 1 - EPS)


def fit_ensemble(P, y):
    """Minimize validation log loss over weights w >= 0, sum w = 1.

    Solved two ways to compare numerical optimizers:
      * SLSQP (gradient-based, handles the constraints directly)
      * differential evolution (population-based global search) on a softmax
        parametrization that makes the problem unconstrained
    """
    k = P.shape[1]
    y = np.asarray(y, float)

    def loss(w):
        return log_loss(y, _blend(w, P))

    slsqp = minimize(loss, np.full(k, 1 / k), method="SLSQP",
                     bounds=[(0, 1)] * k,
                     constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}])

    def softmax(z):
        e = np.exp(z - z.max())
        return e / e.sum()

    de = differential_evolution(lambda z: loss(softmax(z)), [(-6, 6)] * k,
                                seed=config.RANDOM_SEED, tol=1e-8, maxiter=300, polish=True)
    w_slsqp = np.clip(slsqp.x, 0, None); w_slsqp /= w_slsqp.sum()
    w_de = softmax(de.x)
    report = {
        "slsqp": {"weights": w_slsqp.tolist(), "log_loss": loss(w_slsqp), "evaluations": int(slsqp.nfev)},
        "differential_evolution": {"weights": w_de.tolist(), "log_loss": loss(w_de), "evaluations": int(de.nfev)},
    }
    best = w_slsqp if loss(w_slsqp) <= loss(w_de) else w_de
    return best, report


# =============================================================================
# 8. BACKTEST PIPELINE
# =============================================================================
# End-to-end backtest: fit everything chronologically and score unseen seasons.

PHYSICS_MODELS = ["Elo", "Poisson (analytic)", "Monte Carlo engine"]
ENSEMBLE_INPUTS = ["Elo", "Poisson (analytic)", "Monte Carlo engine",
                   "Logistic regression", "Neural network", "Gradient boosting"]


def _json_default(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return str(x)


def season_masks(games):
    s = games["season"].to_numpy()
    return {
        "train": np.isin(s, config.TRAIN_SEASONS),
        "val": s == config.VALIDATION_SEASON,
        "test": np.isin(s, config.TEST_SEASONS),
    }


def run_backtest(games, mc_backend="numpy", mc_sims=config.MC_SIMS_BACKTEST, provenance=None):
    games = games.sort_values("start_utc").reset_index(drop=True)
    masks = season_masks(games)
    y = games["home_win"].to_numpy()
    use_mp = "mp_available" in games and bool(games["mp_available"].any())
    print(f"    data: {config.DATA_LABEL}  ·  MoneyPuck features: {'ON' if use_mp else 'OFF'}")

    print("1/6 Fitting Elo (K, home advantage, season carry-over) on training seasons")
    elo_params = fit_elo(games, masks["train"])
    print(f"    {elo_params}")
    feats, _, _ = build_features(games, {k: elo_params[k] for k in ("k", "home", "carry")})
    enough = ((feats["home_games_before"] >= config.MIN_GAMES)
              & (feats["away_games_before"] >= config.MIN_GAMES)).to_numpy()

    print("2/6 Tuning the Poisson model (decay half-life, prior width) on validation")
    best, poisson_grid = tune_poisson(games, feats, masks["val"])
    print(f"    best: {best}")
    lam_h, lam_a, final_poisson = walk_forward(games, feats, best["half_life"], best["sigma"])
    feats["poisson_xg_diff"] = lam_h - lam_a

    print("3/6 Calibrating Monte Carlo dynamics on training seasons (3-on-3 OT era)")
    tr = masks["train"] & enough
    modern = games["season"].to_numpy() >= config.THREE_ON_THREE_OT_FROM
    if (tr & modern).any():
        tr = tr & modern
    engine, calib = calibrate(
        lam_h[tr], lam_a[tr], games.loc[tr, "home_reg_goals"], games.loc[tr, "away_reg_goals"],
        games.loc[tr, "game_type"], games.loc[tr, "last_period"])
    print(f"    {engine}")

    evaluate = (masks["val"] | masks["test"]) & enough
    preds = games.loc[evaluate, ["game_id", "season", "date", "game_type", "home_name",
                                 "away_name", "home_goals", "away_goals", "home_reg_goals",
                                 "away_reg_goals", "last_period", "home_win"]].copy()
    preds["lam_home"], preds["lam_away"] = lam_h[evaluate], lam_a[evaluate]

    print(f"4/6 Monte Carlo: {mc_sims:,} simulations x {evaluate.sum():,} games ({mc_backend})")
    sim = simulate(lam_h[evaluate], lam_a[evaluate], games.loc[evaluate, "game_type"],
                              mc_sims, engine, backend=mc_backend)
    preds["Monte Carlo engine"] = sim["p_home_win"]
    preds["mc_p_overtime"] = sim["p_overtime"]
    preds["mc_exp_total"] = sim["exp_total"]
    p_an, p_tie = analytic_probability(lam_h[evaluate], lam_a[evaluate],
                                               games.loc[evaluate, "game_type"], engine.ot_factor)
    preds["Poisson (analytic)"] = p_an
    preds["Elo"] = feats.loc[evaluate, "elo_home_prob"].to_numpy()

    print("5/6 Machine learning (walk-forward by season)")
    train_rate = y[masks["train"] & enough].mean()
    preds["Home-ice baseline"] = train_rate
    seasons = [config.VALIDATION_SEASON] + list(config.TEST_SEASONS)
    for name, (factory, cols) in make_models(use_mp).items():
        out = np.full(evaluate.sum(), np.nan)
        for season in seasons:
            fit_mask = (games["season"].to_numpy() < season) & enough
            target = (games["season"].to_numpy() == season)[evaluate]
            if fit_mask.sum() < 200 or not target.any():
                continue
            model = factory().fit(feats.loc[fit_mask, cols], y[fit_mask])
            out[target] = model.predict_proba(feats.loc[evaluate, cols].loc[target])[:, 1]
        preds[name] = out
        print(f"    {name}")

    print("6/6 Ensemble weights on the validation season")
    val = (preds["season"] == config.VALIDATION_SEASON).to_numpy()
    test = np.isin(preds["season"], config.TEST_SEASONS)
    w, ens_report = fit_ensemble(preds.loc[val, ENSEMBLE_INPUTS].to_numpy(), preds.loc[val, "home_win"])
    preds["Ensemble"] = preds[ENSEMBLE_INPUTS].to_numpy() @ w

    model_names = ["Home-ice baseline", *PHYSICS_MODELS, "Logistic (box score only)",
                   *(["Logistic (no MoneyPuck)"] if use_mp else []),
                   "Logistic regression", "Neural network", "Gradient boosting", "Ensemble"]
    yt = preds.loc[test, "home_win"].to_numpy()
    table = pd.DataFrame([{"model": m, **metrics(yt, preds.loc[test, m].to_numpy())}
                          for m in model_names])
    ci = bootstrap(yt, {m: preds.loc[test, m].to_numpy() for m in model_names},
                          baseline="Home-ice baseline")
    table = table.merge(ci, on="model")

    by_season = pd.DataFrame([
        {"season": s, "model": m, **metrics(preds.loc[preds["season"] == s, "home_win"],
                                                  preds.loc[preds["season"] == s, m])}
        for s in seasons for m in model_names if (preds["season"] == s).any()
    ])

    coefs = None
    logistic = make_models(use_mp)["Logistic regression"]
    fit_mask = (games["season"].to_numpy() < min(config.TEST_SEASONS)) & enough
    lr = logistic[0]().fit(feats.loc[fit_mask, logistic[1]], y[fit_mask])
    coefs = pd.Series(lr[-1].coef_[0], index=logistic[1]).sort_values(key=np.abs, ascending=False)

    params = {
        "elo": elo_params,
        "poisson": best,
        "poisson_grid": poisson_grid,
        "engine": engine.as_dict(),
        "engine_calibration": calib,
        "ensemble_inputs": ENSEMBLE_INPUTS,
        "ensemble_weights": w.tolist(),
        "ensemble_optimizers": ens_report,
        "home_rate": float(train_rate),
        "use_moneypuck": use_mp,
        "data_label": config.DATA_LABEL,
        "data": provenance or {},
        "n_games": {"train": int((masks["train"] & enough).sum()),
                    "validation": int(val.sum()), "test": int(test.sum())},
    }

    preds.to_csv(config.RESULTS / "backtest_predictions.csv", index=False)
    table.to_csv(config.RESULTS / "test_metrics.csv", index=False)
    by_season.to_csv(config.RESULTS / "metrics_by_season.csv", index=False)
    coefs.to_csv(config.RESULTS / "logistic_coefficients.csv", header=["coefficient"])
    (config.RESULTS / "model_params.json").write_text(json.dumps(params, indent=2, default=_json_default))
    games.join(feats).to_csv(config.PROCESSED / "games_with_features.csv", index=False)

    return {"games": games, "features": feats, "predictions": preds, "table": table,
            "by_season": by_season, "coefficients": coefs, "params": params,
            "poisson_model": final_poisson, "engine": engine}


# =============================================================================
# 9. FIGURES
# =============================================================================
# Publication-quality figures for the backtest, the physics and the benchmark.

# Fixed color per model (identity never depends on rank or on which subset is shown).
COLORS = {
    "Home-ice baseline": "#8c8c8c",
    "Elo": "#257de0",
    "Poisson (analytic)": "#f47230",
    "Monte Carlo engine": "#00b894",
    "Logistic (box score only)": "#f2a600",
    "Logistic (no MoneyPuck)": "#5a5a5a",
    "Logistic regression": "#ee7fac",
    "Neural network": "#008a17",
    "Gradient boosting": "#6a4ce2",
    "Ensemble": "#ec4647",
}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "lines.linewidth": 2, "legend.frameon": False,
})


def _save(fig, name):
    synthetic = "SYNTHETIC" in config.DATA_LABEL
    fig.text(0.99, -0.01, f"Data: {config.DATA_LABEL}", ha="right", va="top", fontsize=7.5,
             color="#c62828" if synthetic else INK2, fontweight="bold" if synthetic else "normal")
    path = config.FIGURES / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def _test(preds):
    return preds[np.isin(preds["season"], config.TEST_SEASONS)]


# ---------------------------------------------------------------------------
# Model evaluation

def model_comparison(table):
    t = table[table["model"] != "Home-ice baseline"].sort_values("gain_vs_baseline")
    fig, ax = plt.subplots(figsize=(7, 4))
    y = np.arange(len(t))
    for i, row in enumerate(t.itertuples()):
        c = COLORS[row.model]
        ax.plot([1000 * row.gain_lo, 1000 * row.gain_hi], [i, i], color=c, lw=2)
        ax.plot(1000 * row.gain_vs_baseline, i, "o", color=c, ms=8, mec="white", mew=2)
    ax.axvline(0, color=INK2, lw=1, ls="--")
    ax.set_yticks(y, t["model"])
    ax.set_xlabel("Log-loss improvement over home-ice baseline (×10⁻³)  →  better")
    ax.set_title("Out-of-sample skill with 95% bootstrap intervals")
    return _save(fig, "01_model_comparison")


def calibration(preds, names=("Elo", "Monte Carlo engine", "Logistic regression", "Ensemble"), bins=10):
    t = _test(preds)
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--", label="Perfect calibration")
    for name in names:
        p, y = t[name].to_numpy(), t["home_win"].to_numpy()
        edges = np.quantile(p, np.linspace(0, 1, bins + 1))
        which = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
        xs = [p[which == b].mean() for b in range(bins) if (which == b).any()]
        ys = [y[which == b].mean() for b in range(bins) if (which == b).any()]
        ax.plot(xs, ys, "-o", color=COLORS[name], ms=6, mec="white", mew=1.5, label=name)
    lo, hi = np.quantile(t[list(names)].to_numpy(), [0.01, 0.99])
    ax.set_xlim(lo - 0.03, hi + 0.03); ax.set_ylim(lo - 0.08, hi + 0.08)
    ax.set_xlabel("Predicted home-win probability (decile mean)")
    ax.set_ylabel("Observed home-win fraction")
    ax.set_title("Probability calibration (test seasons)")
    ax.legend(loc="upper left")
    return _save(fig, "02_calibration")


def roc(preds, names=("Elo", "Monte Carlo engine", "Gradient boosting", "Ensemble")):
    t = _test(preds)
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--")
    from sklearn.metrics import roc_auc_score
    for name in names:
        fpr, tpr, _ = roc_curve(t["home_win"], t[name])
        auc = roc_auc_score(t["home_win"], t[name])
        ax.plot(fpr, tpr, color=COLORS[name], label=f"{name}  (AUC {auc:.3f})")
    ax.set_xlabel("False-positive rate"); ax.set_ylabel("True-positive rate")
    ax.set_title("ROC curves (test seasons)")
    ax.legend(loc="lower right")
    return _save(fig, "03_roc")


def accuracy_by_season(by_season, names=("Home-ice baseline", "Elo", "Monte Carlo engine", "Ensemble")):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    seasons = sorted(by_season["season"].unique())
    width = 0.8 / len(names)
    for i, name in enumerate(names):
        d = by_season[by_season["model"] == name].set_index("season").reindex(seasons)
        ax.bar(np.arange(len(seasons)) + (i - len(names) / 2 + 0.5) * width, 100 * d["accuracy"],
               width * 0.92, color=COLORS[name], label=name)
    ax.set_xticks(range(len(seasons)), [f"{s}-{str(s + 1)[-2:]}" + (" (val)" if s == config.VALIDATION_SEASON else "")
                                        for s in seasons])
    ax.set_ylim(45, max(65, 100 * by_season["accuracy"].max() + 2))
    ax.set_ylabel("Winner accuracy (%)")
    ax.set_title("Accuracy by season")
    ax.legend(ncol=2, loc="upper left")
    return _save(fig, "04_accuracy_by_season")


def coefficients(coefs):
    c = coefs.sort_values()
    fig, ax = plt.subplots(figsize=(6.5, 5))
    colors = ["#257de0" if v > 0 else "#f47230" for v in c]
    ax.barh(c.index, c.values, color=colors, height=0.7)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_xlabel("Logistic coefficient per standard deviation (→ favors home team)")
    ax.set_title("Which pregame quantities carry signal?")
    return _save(fig, "05_logistic_coefficients")


# ---------------------------------------------------------------------------
# Physics of the game model

def margin_distribution(preds, engine, n=400, max_games=2000):
    """Observed regulation goal margins vs. the engine with and without dynamics."""
    t = _test(preds).sample(min(max_games, len(_test(preds))), random_state=0)
    lh, la = t["lam_home"].to_numpy(), t["lam_away"].to_numpy()
    plain = EngineParams(score_effect=0, en_rate=0, en_boost=1, ot_factor=engine.ot_factor)
    h0, a0 = regulation_numpy(lh, la, n, plain, 1)
    h1, a1 = regulation_numpy(lh, la, n, engine, 2)
    obs = margin_histogram(t["home_reg_goals"], t["away_reg_goals"])
    m0, m1 = margin_histogram(h0, a0), margin_histogram(h1, a1)
    x = np.arange(-4, 5)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x, 100 * obs, 0.8, color="#d9d9d9", label="Observed (test seasons)")
    ax.plot(x, 100 * m0, "-o", color=COLORS["Poisson (analytic)"], ms=6, mec="white", mew=1.5,
            label="Independent Poisson (no dynamics)")
    ax.plot(x, 100 * m1, "-o", color=COLORS["Monte Carlo engine"], ms=6, mec="white", mew=1.5,
            label="Monte Carlo engine (score effects + pulled goalie)")
    ax.set_xticks(x, ["≤−4", "−3", "−2", "−1", "0\n(tie → OT)", "+1", "+2", "+3", "≥+4"])
    ax.set_xlabel("Regulation goal margin (home − away)")
    ax.set_ylabel("Share of games (%)")
    ax.set_title("Game dynamics reshape the margin distribution")
    ax.legend(loc="upper left", fontsize=8.5)
    return _save(fig, "06_margin_distribution")


def score_heatmap(matrix, home, away, p_home, p_ot, exp_total, name="07_score_heatmap"):
    k = 8
    m = matrix[:k + 1, :k + 1] * 100
    fig, ax = plt.subplots(figsize=(6, 5.2))
    im = ax.imshow(m, origin="lower", cmap="Blues")
    for i in range(k + 1):
        for j in range(k + 1):
            if m[i, j] >= 1.0:
                ax.text(j, i, f"{m[i, j]:.1f}", ha="center", va="center", fontsize=7,
                        color="white" if m[i, j] > m.max() * 0.55 else INK)
    ax.set_xticks(range(k + 1)); ax.set_yticks(range(k + 1))
    ax.set_xlabel(f"{away} goals (final)"); ax.set_ylabel(f"{home} goals (final)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Probability (%)")
    ax.set_title(f"{away} @ {home}  (Monte Carlo)\nP({home} win) {100 * p_home:.1f}%  ·  OT {100 * p_ot:.1f}%"
                 f"  ·  E[total] {exp_total:.2f}", fontsize=10.5)
    return _save(fig, name)


def total_goals(preds, engine, n=400, max_games=2000):
    t = _test(preds).sample(min(max_games, len(_test(preds))), random_state=1)
    sim = simulate(t["lam_home"], t["lam_away"], t["game_type"], n, engine, seed=3)
    # Re-simulate to get the per-game totals distribution
    h, a = regulation_numpy(t["lam_home"].to_numpy(), t["lam_away"].to_numpy(), n, engine, 4)
    h, a, _, _ = resolve_ties(h, a, t["lam_home"], t["lam_away"], t["game_type"], engine, 5)
    sim_tot = np.bincount(np.minimum(h + a, 12).ravel(), minlength=13) / h.size
    obs_tot = np.bincount(np.minimum(t["home_goals"] + t["away_goals"], 12), minlength=13) / len(t)
    x = np.arange(13)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x, 100 * obs_tot, 0.8, color="#d9d9d9", label="Observed")
    ax.plot(x, 100 * sim_tot, "-o", color=COLORS["Monte Carlo engine"], ms=6, mec="white", mew=1.5,
            label="Monte Carlo engine")
    ax.set_xticks(x, [str(i) for i in range(12)] + ["12+"])
    ax.set_xlabel("Total goals (final score)"); ax.set_ylabel("Share of games (%)")
    ax.set_title(f"Total goals: observed mean {obs_tot @ x:.2f}, simulated {sim['exp_total'].mean():.2f}")
    ax.legend()
    return _save(fig, "08_total_goals")


def elo_history(games, elo_params, top=4):
    elo = Elo(elo_params["k"], elo_params["home"], elo_params["carry"])
    history = defaultdict(list)
    names = {}
    last_season = {}
    for g in games.itertuples(index=False):
        elo.update(g.home_id, g.away_id, g.season, g.home_goals, g.away_goals, g.neutral)
        d = pd.Timestamp(g.date)
        for team in (g.home_id, g.away_id):
            if last_season.get(team, g.season) != g.season:   # break the line over the offseason
                history[team].append((d, np.nan))
            last_season[team] = g.season
            history[team].append((d, elo.ratings[team]))
        names[g.home_id], names[g.away_id] = g.home_abbrev, g.away_abbrev
    final = sorted(history, key=lambda t: history[t][-1][1])  # last entry is never NaN
    chosen = final[-2:] + final[:2] if top >= 4 else final[-top:]
    palette = ["#257de0", "#00b894", "#f47230", "#6a4ce2"]
    fig, ax = plt.subplots(figsize=(8, 4))
    for team in history:
        d, r = zip(*history[team])
        ax.plot(d, r, color="#d9d9d9", lw=0.8, zorder=1)
    for c, team in zip(palette, chosen):
        d, r = zip(*history[team])
        ax.plot(d, r, color=c, lw=2, zorder=2, label=names[team])
    ax.axhline(1500, color=INK2, lw=1, ls="--")
    ax.set_ylabel("Elo rating"); ax.set_title("Dynamic Elo ratings (current best two and worst two highlighted)")
    ax.legend(ncol=4, loc="upper left")
    return _save(fig, "09_elo_history")


def team_pca(games):
    """PCA of team-season statistical profiles ('finding structure in data')."""
    long = []
    for side, other in [("home", "away"), ("away", "home")]:
        d = pd.DataFrame({
            "season": games["season"], "team": games[f"{side}_abbrev"],
            "gf": games[f"{side}_goals"], "ga": games[f"{other}_goals"],
            "sf": games[f"{side}_shots"], "sa": games[f"{other}_shots"],
            "ppg": games[f"{side}_pp_goals"], "pim": games[f"{side}_pim"],
            "saves": games[f"{side}_saves"], "shots_against": games[f"{side}_shots_against"],
            "win": games["home_win"] if side == "home" else 1 - games["home_win"],
        })
        long.append(d)
    long = pd.concat(long)
    agg = long.groupby(["season", "team"]).sum(numeric_only=True)
    n = long.groupby(["season", "team"]).size()
    X = pd.DataFrame({
        "Goals for / game": agg["gf"] / n, "Goals against / game": agg["ga"] / n,
        "Shot share": agg["sf"] / (agg["sf"] + agg["sa"]), "PP goals / game": agg["ppg"] / n,
        "PIM / game": agg["pim"] / n, "Save %": agg["saves"] / agg["shots_against"],
    })
    win = agg["win"] / n
    Z = StandardScaler().fit_transform(X)
    pca = PCA(n_components=2).fit(Z)
    P = pca.transform(Z)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sc = ax.scatter(P[:, 0], P[:, 1], c=100 * win, cmap="Blues", s=40, edgecolor="white", lw=1)
    fig.colorbar(sc, ax=ax, label="Win %")
    scale = 0.9 * np.abs(P).max()
    placed = []
    order = np.argsort(-np.hypot(pca.components_[0], pca.components_[1]))
    for j in order:
        col = X.columns[j]
        vx, vy = scale * pca.components_[0, j], scale * pca.components_[1, j]
        ax.annotate("", (vx, vy), (0, 0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2))
        tx, ty = 1.08 * vx, 1.08 * vy
        while any(abs(ty - py) < 0.42 and abs(tx - px) < 1.8 for px, py in placed):
            ty += 0.42 if vy >= 0 else -0.42        # nudge until labels no longer collide
        placed.append((tx, ty))
        ax.text(tx, ty, col, fontsize=8.5, color=INK, ha="left" if vx >= 0 else "right",
                va="center", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    # Widen the axes so no arrow label is clipped at the edge.
    fig.canvas.draw()
    inv = ax.transData.inverted()
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    for text in ax.texts:
        (bx0, by0), (bx1, by1) = inv.transform(text.get_window_extent())
        x0, x1, y0, y1 = min(x0, bx0), max(x1, bx1), min(y0, by0), max(y1, by1)
    pad = 0.03 * (x1 - x0)
    ax.set_xlim(x0 - pad, x1 + pad)
    ax.set_ylim(y0 - pad, y1 + pad)
    ev = pca.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({100 * ev[0]:.0f}% of variance)"); ax.set_ylabel(f"PC2 ({100 * ev[1]:.0f}%)")
    ax.set_title("PCA of team-season profiles")
    return _save(fig, "10_team_pca")


def plot_poisson_grid(grid):
    g = pd.DataFrame(grid).pivot(index="sigma", columns="half_life", values="val_loglik_per_game")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    im = ax.imshow(g.values, cmap="Blues", aspect="auto", origin="lower")
    ax.set_xticks(range(g.shape[1]), g.columns); ax.set_yticks(range(g.shape[0]), g.index)
    for i in range(g.shape[0]):
        for j in range(g.shape[1]):
            ax.text(j, i, f"{g.values[i, j]:.4f}", ha="center", va="center", fontsize=8,
                    color="white" if g.values[i, j] > np.nanquantile(g.values, 0.6) else INK)
    ax.grid(False)
    ax.set_xlabel("Exponential-decay half-life (days)"); ax.set_ylabel("Prior width σ")
    fig.colorbar(im, ax=ax, label="Validation log-likelihood / game")
    ax.set_title("Bayesian Poisson model: hyperparameter search")
    return _save(fig, "11_poisson_tuning")


# ---------------------------------------------------------------------------
# Numerical methods (from benchmark_mc.py output)

def plot_benchmark(bench):
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    colors = {"python": "#f47230", "numpy": "#257de0", "jax": "#00b894"}
    for backend, d in bench.groupby("backend"):
        ax.loglog(d["sims"], d["seconds"], "-o", color=colors[backend], ms=6, mec="white", mew=1.5,
                  label={"python": "Pure Python loops", "numpy": "NumPy (vectorized)",
                         "jax": "JAX (jit + lax.scan)"}[backend])
    ax.set_xlabel("Simulated games"); ax.set_ylabel("Wall time (s)")
    ax.set_title("Monte Carlo runtime by implementation")
    ax.legend()
    return _save(fig, "12_runtime_benchmark")


def plot_convergence(conv):
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.loglog(conv["sims"], conv["rms_error"], "o", color="#257de0", ms=7, mec="white", mew=1.5,
              label="RMS error over repeated runs")
    n = conv["sims"].to_numpy()
    p = conv["p_ref"].iloc[0]
    ax.loglog(n, np.sqrt(p * (1 - p) / n), color=INK2, lw=1.5, ls="--",
              label=r"$\sqrt{p(1-p)/N}$ (binomial theory)")
    ax.set_xlabel("Simulations N"); ax.set_ylabel("Error in P(home win)")
    ax.set_title(r"Monte Carlo convergence: error $\propto N^{-1/2}$")
    ax.legend()
    return _save(fig, "13_mc_convergence")


def make_all(result):
    paths = [
        model_comparison(result["table"]),
        calibration(result["predictions"]),
        roc(result["predictions"]),
        accuracy_by_season(result["by_season"]),
        coefficients(result["coefficients"]),
        margin_distribution(result["predictions"], result["engine"]),
        total_goals(result["predictions"], result["engine"]),
        elo_history(result["games"], result["params"]["elo"]),
        team_pca(result["games"]),
        plot_poisson_grid(result["params"]["poisson_grid"]),
    ]
    return paths


# =============================================================================
# 10. SYNTHETIC LEAGUE (offline testing without internet)
# =============================================================================
# A synthetic NHL-like league for testing the pipeline without network access.
#
# Teams have slowly drifting shot and finishing strengths, two goalies each with
# a true save percentage, and a realistic schedule. Games are generated from
# shots and saves (not from the Monte Carlo engine) so the models are tested on
# data they did not generate themselves.

SYNTH_TEAMS = list(config.ARENAS)[:32]


def make_league(seasons=(2021, 2022, 2023, 2024, 2025), games_per_team=82, seed=0):
    rng = np.random.default_rng(seed)
    n = len(SYNTH_TEAMS)
    shot_for = rng.normal(0, 0.08, n)
    shot_against = rng.normal(0, 0.08, n)
    goalie_sv = {(t, k): rng.normal(0.905, 0.008) for t in range(n) for k in range(2)}
    rows, gid = [], 0
    for season in seasons:
        shot_for = 0.6 * shot_for + rng.normal(0, 0.06, n)
        shot_against = 0.6 * shot_against + rng.normal(0, 0.06, n)
        day = date(season, 10, 10)
        n_games = n * games_per_team // 2
        played = 0
        while played < n_games:
            order = rng.permutation(n)
            for k in range(0, rng.integers(4, 12) * 2, 2):
                hi, ai = order[k], order[k + 1]
                gid += 1
                played += 1
                hg_id = int(rng.random() < 0.3)
                ag_id = int(rng.random() < 0.3)
                hs = rng.poisson(31 * np.exp(shot_for[hi] - shot_against[ai] + 0.03))
                as_ = rng.poisson(31 * np.exp(shot_for[ai] - shot_against[hi]))
                hgoal = rng.binomial(hs, 1 - goalie_sv[(ai, ag_id)])
                agoal = rng.binomial(as_, 1 - goalie_sv[(hi, hg_id)])
                # crude late-game empty-netters
                if abs(hgoal - agoal) == 1 and rng.random() < 0.25:
                    if hgoal > agoal: hgoal += 1
                    else: agoal += 1
                reg_h, reg_a = hgoal, agoal
                last = "REG"
                if hgoal == agoal:
                    last = "OT" if rng.random() < 0.62 else "SO"
                    if rng.random() < 0.52: hgoal += 1
                    else: agoal += 1
                rows.append({
                    "game_id": gid, "season": season, "game_type": 2,
                    "date": day.isoformat(), "start_utc": f"{day.isoformat()}T23:{k:02d}:00Z",
                    "neutral": False, "last_period": last,
                    "home_id": hi + 1, "away_id": ai + 1,
                    "home_abbrev": SYNTH_TEAMS[hi], "away_abbrev": SYNTH_TEAMS[ai],
                    "home_name": SYNTH_TEAMS[hi], "away_name": SYNTH_TEAMS[ai],
                    "home_goals": hgoal, "away_goals": agoal,
                    "home_shots": hs, "away_shots": as_,
                    "home_pp_goals": rng.binomial(hgoal, 0.2), "away_pp_goals": rng.binomial(agoal, 0.2),
                    "home_pim": 2 * rng.poisson(4), "away_pim": 2 * rng.poisson(4),
                    "home_starter": 1000 * (hi + 1) + hg_id, "away_starter": 1000 * (ai + 1) + ag_id,
                    "home_saves": as_ - agoal + (0 if reg_a == agoal else 0),
                    "away_saves": hs - min(hgoal, hs),
                    "home_shots_against": as_, "away_shots_against": hs,
                    "home_reg_goals": reg_h, "away_reg_goals": reg_a,
                    "home_win": int(hgoal > agoal),
                })
                if played >= n_games:
                    break
            day += timedelta(days=1)
    games = pd.DataFrame(rows)
    games["source"] = "synthetic"   # never accepted by the real backtest
    return games


def make_fake_moneypuck(games, path, seed=0):
    """Write a CSV in MoneyPuck's all_teams.csv layout for the synthetic games (testing only)."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in games.itertuples(index=False):
        so = g.last_period == "SO"
        for side, other, ha in (("home", "away", "HOME"), ("away", "home", "AWAY")):
            side_won = (g.home_win == 1) == (side == "home")
            gf = getattr(g, f"{side}_goals") - int(so and side_won)
            ga = getattr(g, f"{other}_goals") - int(so and not side_won)
            sf, sa = getattr(g, f"{side}_shots"), getattr(g, f"{other}_shots")
            base = {"gameId": g.game_id, "season": g.season, "playerTeam": getattr(g, f"{side}_abbrev"),
                    "opposingTeam": getattr(g, f"{other}_abbrev"), "home_or_away": ha,
                    "gameDate": g.date.replace("-", ""), "position": "Team Level", "playoffGame": 0}
            for situation, toi in (("all", 3600), ("5on5", 2900), ("5on4", 240), ("4on5", 240)):
                frac = toi / 3600
                rows.append({**base, "situation": situation, "iceTime": toi,
                             "xGoalsFor": frac * sf * 0.095 * rng.lognormal(0, 0.2),
                             "xGoalsAgainst": frac * sa * 0.095 * rng.lognormal(0, 0.2),
                             "goalsFor": gf if situation == "all" else 0,
                             "goalsAgainst": ga if situation == "all" else 0,
                             "shotsOnGoalFor": round(frac * sf), "shotsOnGoalAgainst": round(frac * sa),
                             "shotAttemptsFor": round(frac * sf * 1.8),
                             "shotAttemptsAgainst": round(frac * sa * 1.8),
                             "unblockedShotAttemptsFor": round(frac * sf * 1.35),
                             "unblockedShotAttemptsAgainst": round(frac * sa * 1.35),
                             "highDangerShotsFor": round(frac * sf * 0.2),
                             "highDangerShotsAgainst": round(frac * sa * 0.2)})
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


# =============================================================================
# 11. COMMANDS
# =============================================================================

def cmd_backtest(use_jax=False, sims=None, offline=False, refresh_moneypuck=False):
    """Download real data, validate it, run the chronological backtest and make figures."""
    sims = sims or config.MC_SIMS_BACKTEST
    start = time.time()
    if offline:
        path = config.PROCESSED / "games.csv"
        if not path.exists():
            raise SystemExit("No downloaded game table yet; run without --offline first.")
        games = pd.read_csv(path)
    else:
        print("Loading NHL games from the NHL API (first run downloads every boxscore; then cached)")
        games = load_games(config.SEASONS)
    if "source" not in games or not games["source"].eq("nhl_api").all():
        raise SystemExit("Refusing to backtest: the game table is not 100% real NHL API data.")

    print("\nValidating the NHL game table")
    games, validation = validate_games(games)
    print(f"  {validation['n_games']:,} games; seasons "
          + ", ".join(f"{s}-{str(s + 1)[-2:]}: {c['regular']}+{c['playoffs']}"
                      for s, c in validation["coverage"].items()))

    print("\nAdding MoneyPuck.com advanced statistics")
    games, mp_report = add_moneypuck(games, refresh=refresh_moneypuck)
    config.DATA_LABEL = "NHL API" + (" + MoneyPuck.com" if mp_report.get("used") else "")
    provenance = {"source": "real NHL data", "seasons": config.SEASONS,
                  "validation": validation, "moneypuck": mp_report}
    (config.RESULTS / "data_validation.json").write_text(
        json.dumps(provenance, indent=2, default=_json_default))
    print(f"  validation report: {(config.RESULTS / 'data_validation.json').relative_to(config.ROOT)}\n")

    result = run_backtest(games, mc_backend="jax" if use_jax else "numpy", mc_sims=sims,
                          provenance=provenance)

    pd.set_option("display.width", 160)
    cols = ["model", "accuracy", "log_loss", "brier", "roc_auc", "ece", "gain_lo", "gain_hi"]
    print(f"\nTest seasons {config.TEST_SEASONS}: {result['params']['n_games']['test']:,} games")
    print(result["table"][cols].round(4).to_string(index=False))
    print("\nLower log loss / Brier / ECE are better. gain_lo..gain_hi is the 95% bootstrap")
    print("interval for log-loss improvement over always predicting the home-ice rate.")
    print("\nEnsemble weights:", dict(zip(ENSEMBLE_INPUTS,
                                         [round(w, 3) for w in result["params"]["ensemble_weights"]])))
    print("\nMaking figures...")
    for path in make_all(result):
        print(f"  {path.relative_to(config.ROOT)}")
    print(f"\nDone in {(time.time() - start) / 60:.1f} min. Everything is in {config.ROOT}")
    return result


def time_backend(backend, sims, prm, repeats=3):
    lam_h, lam_a = np.array([3.2]), np.array([2.8])
    if backend == "jax":  # compile once before timing
        simulate(lam_h, lam_a, 2, sims, prm, backend="jax")
    best = np.inf
    for r in range(repeats):
        t = time.perf_counter()
        simulate(lam_h, lam_a, 2, sims, prm, backend=backend, seed=r)
        best = min(best, time.perf_counter() - t)
    return best


def cmd_benchmark():
    """Runtime of the three Monte Carlo implementations and the N^(-1/2) convergence law."""
    prm = EngineParams()
    backends = ["python", "numpy"]
    try:
        import jax  # noqa: F401
        backends.append("jax")
    except ImportError:
        print("JAX not installed; skipping it (pip install jax)")

    rows = []
    for backend in backends:
        sizes = [100, 1_000, 10_000, 30_000] if backend == "python" else \
                [100, 1_000, 10_000, 100_000, 1_000_000]
        for n in sizes:
            sec = time_backend(backend, n, prm, repeats=1 if (backend == "python" and n > 1000) else 3)
            rows.append({"backend": backend, "sims": n, "seconds": sec, "sims_per_second": n / sec})
            print(f"  {backend:>6}  N={n:>9,}  {sec:8.4f} s  ({n / sec:,.0f} games/s)")
    bench = pd.DataFrame(rows)
    bench.to_csv(config.RESULTS / "mc_benchmark.csv", index=False)
    py = bench[bench.backend == "python"]["sims_per_second"].max()
    for b in backends[1:]:
        print(f"  peak speedup {b} vs pure Python: {bench[bench.backend == b]['sims_per_second'].max() / py:,.0f}x")

    print("\nConvergence study")
    ref = simulate([3.2], [2.8], 2, 4_000_000, prm, seed=999)["p_home_win"][0]
    conv = []
    for n in [100, 300, 1_000, 3_000, 10_000, 30_000, 100_000, 300_000]:
        est = [simulate([3.2], [2.8], 2, n, prm, seed=s)["p_home_win"][0] for s in range(40)]
        rms = float(np.sqrt(np.mean((np.array(est) - ref) ** 2)))
        conv.append({"sims": n, "rms_error": rms, "p_ref": ref})
        print(f"  N={n:>8,}  RMS error {rms:.5f}")
    conv = pd.DataFrame(conv)
    conv.to_csv(config.RESULTS / "mc_convergence.csv", index=False)
    slope = np.polyfit(np.log(conv["sims"]), np.log(conv["rms_error"]), 1)[0]
    print(f"  fitted log-log slope {slope:.3f} (theory -0.5)")
    print(plot_benchmark(bench).relative_to(config.ROOT))
    print(plot_convergence(conv).relative_to(config.ROOT))


def cmd_predict(text=None, backend="numpy"):
    """Predict every game on a date with all models plus a 100,000-game simulation.

    Run `backtest` once first: it stores the tuned Elo, Poisson, engine and
    ensemble parameters reused here. Only games before the date are used, so a
    past date is an honest test (its actual results are shown).
    """
    text = text or input("Enter the game date (YYYY-MM-DD): ").strip()
    try:
        day = datetime.strptime(text, "%Y-%m-%d").date()
    except ValueError:
        print("Use the format YYYY-MM-DD, e.g. 2027-01-15.")
        return
    params_file = config.RESULTS / "model_params.json"
    if not params_file.exists():
        print("Run `python icepredict.py backtest` first to fit and store the model parameters.")
        return
    prm = json.loads(params_file.read_text())

    season = season_of(day)
    seasons = [s for s in config.SEASONS if s <= season] or [season]
    if season not in seasons:
        seasons.append(season)
    print(f"Loading games before {day}...")
    games = load_games(seasons, before=day)
    games, _ = validate_games(games)
    config.USE_MONEYPUCK = config.USE_MONEYPUCK and bool(prm.get("use_moneypuck", False))
    games, _ = add_moneypuck(games)
    use_mp = bool(games["mp_available"].any())
    if prm.get("use_moneypuck") and not use_mp:
        print("WARNING: the backtest used MoneyPuck but no MoneyPuck rows matched; MoneyPuck features "
              "fall back to neutral values.")
    games = games.sort_values("start_utc").reset_index(drop=True)
    scheduled = get_games_on_date(day)
    if not scheduled:
        print(f"No NHL games found on {day}.")
        return
    slate = pd.DataFrame([scheduled_row(g) for g in scheduled])

    elo_params = {k: prm["elo"][k] for k in ("k", "home", "carry")}
    feats, slate_feats, _ = build_features(games, elo_params, slate)

    hl, sigma = prm["poisson"]["half_life"], prm["poisson"]["sigma"]
    lam_h_hist, lam_a_hist, _ = walk_forward(games, feats, hl, sigma)
    feats["poisson_xg_diff"] = lam_h_hist - lam_a_hist
    model = PoissonModel(set(games["home_id"]) | set(games["away_id"])
                         | set(slate["home_id"]) | set(slate["away_id"]), hl, sigma)
    past = games.join(feats[["home_goalie_sv", "away_goalie_sv", "league_sv"]])
    past["date"] = past["date"].astype("datetime64[ns]")
    model.fit(past, day)
    lam_h, lam_a = model.rates(slate.join(slate_feats))
    slate_feats["poisson_xg_diff"] = lam_h - lam_a

    engine = EngineParams(**prm["engine"])
    print(f"Simulating {config.MC_SIMS_PREDICT:,} games per matchup ({backend})...")
    sim = simulate(lam_h, lam_a, slate["game_type"], config.MC_SIMS_PREDICT, engine,
                   backend=backend, return_matrix=True)
    p_an, _ = analytic_probability(lam_h, lam_a, slate["game_type"], engine.ot_factor)

    out = slate[["game_id", "away_name", "home_name"]].copy()
    out["Elo"] = slate_feats["elo_home_prob"].to_numpy()
    out["Poisson (analytic)"] = p_an
    out["Monte Carlo engine"] = sim["p_home_win"]
    enough = ((feats["home_games_before"] >= config.MIN_GAMES)
              & (feats["away_games_before"] >= config.MIN_GAMES)).to_numpy()
    y = games["home_win"].to_numpy()
    for name, (factory, cols) in make_models(use_mp).items():
        fitted = factory().fit(feats.loc[enough, cols], y[enough])
        out[name] = fitted.predict_proba(slate_feats[cols])[:, 1]

    out["Ensemble"] = out[ENSEMBLE_INPUTS].to_numpy() @ np.array(prm["ensemble_weights"])
    out["xg_home"], out["xg_away"] = lam_h, lam_a
    out["p_overtime"] = sim["p_overtime"]
    out["exp_total"] = sim["exp_total"]
    out["predicted_winner"] = np.where(out["Ensemble"] >= 0.5, out["home_name"], out["away_name"])
    out["win_probability"] = np.maximum(out["Ensemble"], 1 - out["Ensemble"])
    finals = {g["id"]: g for g in scheduled if g.get("gameState") in config.FINAL_STATES}
    out["actual_winner"] = [
        (g["homeTeam"]["abbrev"] if g["homeTeam"]["score"] > g["awayTeam"]["score"] else g["awayTeam"]["abbrev"])
        if (g := finals.get(i)) else "" for i in out["game_id"]
    ]
    path = config.RESULTS / f"predictions_{day}.csv"
    out.to_csv(path, index=False)

    print(f"\nNHL predictions for {day}\n")
    for i, r in out.iterrows():
        print(f"{r.away_name} @ {r.home_name}")
        print(f"   Pick: {r.predicted_winner}  ({100 * r.win_probability:.1f}%)"
              + (f"   actual: {r.actual_winner}" if r.actual_winner else ""))
        print(f"   Expected goals {r.xg_away:.2f} - {r.xg_home:.2f} (regulation)  ·  "
              f"E[total] {r.exp_total:.2f}  ·  P(OT) {100 * r.p_overtime:.1f}%")
        print("   Home win by model: " + "  ".join(
            f"{m.split(' (')[0]} {100 * r[m]:.0f}%" for m in
            ["Elo", "Monte Carlo engine", "Logistic regression", "Neural network", "Gradient boosting"]))
        score_heatmap(sim["score_matrix"][i], r.home_name, r.away_name,
                      sim["p_home_win"][i], sim["p_overtime"][i], sim["exp_total"][i],
                      name=f"heatmap_{day}_{slate.loc[i, 'away_abbrev']}_at_{slate.loc[i, 'home_abbrev']}")
        print()
    print(f"Saved {path.relative_to(config.ROOT)} and score heatmaps in figures/.")
    return out


def cmd_test():
    """Offline end-to-end check: parser, engine vs closed form, full pipeline on fake data."""
    # Parse a boxscore shaped exactly like api-web.nhle.com's.
    def team(id_, ab, score, sog):
        return {"id": id_, "abbrev": ab, "score": score, "sog": sog,
                "placeName": {"default": ab}, "commonName": {"default": "Team"}}

    def side(goalie, saves, shots):
        return {"forwards": [{"powerPlayGoals": 1, "pim": 2}], "defense": [{"powerPlayGoals": 0, "pim": 0}],
                "goalies": [{"playerId": goalie, "starter": True, "toi": "64:10", "saves": saves,
                             "shotsAgainst": shots, "saveShotsAgainst": f"{saves}/{shots}"}]}

    box = {"id": 2024020500, "season": 20242025, "gameDate": "2024-12-17",
           "homeTeam": team(12, "CAR", 4, 29), "awayTeam": team(2, "NYI", 3, 32),
           "gameOutcome": {"lastPeriodType": "OT"},
           "playerByGameStats": {"homeTeam": side(1, 29, 32), "awayTeam": side(2, 25, 29)}}
    row = flatten_game({"gameType": 2, "startTimeUTC": "2024-12-18T00:00:00Z"}, box)
    assert row["season"] == 2024 and row["home_win"] == 1
    assert (row["home_reg_goals"], row["away_reg_goals"]) == (3, 3)
    print("boxscore parser OK")

    # With dynamics off, the engine must reproduce the closed-form Poisson answer.
    plain = EngineParams(score_effect=0, en_rate=0, en_boost=1, ot_factor=1.8, dt=0.1)
    sim = simulate([3.3], [2.7], 2, 400_000, plain)
    exact, tie = analytic_probability(3.3, 2.7, 2, 1.8)
    assert abs(sim["p_home_win"][0] - exact[0]) < 0.004 and abs(sim["p_overtime"][0] - tie[0]) < 0.004
    po = simulate([3.0], [3.0], 3, 200_000, EngineParams())
    assert abs(po["p_home_win"][0] - 0.5) < 0.005 and po["p_shootout"][0] == 0
    print(f"engine vs closed form OK  (MC {sim['p_home_win'][0]:.4f}, exact {exact[0]:.4f})")

    # Whole pipeline on a synthetic 5-season league, clearly labeled, in a separate folder.
    saved = {k: getattr(config, k) for k in
             ["TRAIN_SEASONS", "VALIDATION_SEASON", "TEST_SEASONS", "SEASONS", "RESULTS", "FIGURES",
              "PROCESSED", "DATA_LABEL", "MONEYPUCK_CSV", "USE_MONEYPUCK"]}
    config.TRAIN_SEASONS, config.VALIDATION_SEASON, config.TEST_SEASONS = [2021, 2022], 2023, [2024, 2025]
    config.SEASONS = [2021, 2022, 2023, 2024, 2025]
    test_root = config.ROOT / "synthetic_test"
    config.RESULTS, config.FIGURES, config.PROCESSED = test_root / "results", test_root / "figures", test_root / "processed"
    config.DATA_LABEL = "SYNTHETIC test league - not real NHL data"
    config.make_folders()
    try:
        games = make_league()
        games, validation = validate_games(games)
        assert validation["duplicate_games_dropped"] == 0
        # MoneyPuck path: write a file in MoneyPuck's layout, then parse, validate and merge it.
        config.USE_MONEYPUCK = True
        config.MONEYPUCK_CSV = make_fake_moneypuck(games, test_root / "fake_moneypuck_all_teams.csv")
        games, mp_report = add_moneypuck(games)
        assert mp_report["match_rate"] == 1.0 and mp_report["goal_agreement_rate"] == 1.0, mp_report
        print("MoneyPuck parser + merge OK")
        assert not games["source"].eq("nhl_api").all()   # the real backtest would refuse this table

        t = time.time()
        result = run_backtest(games, mc_sims=2000, provenance={"source": "SYNTHETIC"})
        table = result["table"]
        assert table["log_loss"].notna().all()
        assert "Logistic (no MoneyPuck)" in set(table["model"])
        assert abs(sum(result["params"]["ensemble_weights"]) - 1) < 1e-6
        for p in make_all(result):
            assert p.exists()
        print(table[["model", "accuracy", "log_loss", "ece"]].round(4).to_string(index=False))
        print(f"pipeline OK in {time.time() - t:.0f} s  (SYNTHETIC data: numbers are meaningless)")
    finally:
        for k, v in saved.items():
            setattr(config, k, v)
    print("\nALL OFFLINE TESTS PASSED")


def main():
    parser = argparse.ArgumentParser(description="IcePredict: NHL win probabilities from a stochastic game engine")
    sub = parser.add_subparsers(dest="command")
    b = sub.add_parser("backtest", help="download data, fit, evaluate on unseen seasons, make figures")
    b.add_argument("--jax", action="store_true", help="use the JAX Monte Carlo backend")
    b.add_argument("--sims", type=int, default=config.MC_SIMS_BACKTEST, help="simulations per game")
    b.add_argument("--offline", action="store_true", help="reuse the downloaded game table")
    b.add_argument("--first-season", type=int, default=None,
                   help=f"earliest season to load (>= {config.FIRST_SUPPORTED_SEASON}); default 2015")
    b.add_argument("--refresh-moneypuck", action="store_true", help="re-download MoneyPuck data")
    p = sub.add_parser("predict", help="predict every game on a date")
    p.add_argument("date", nargs="?", help="YYYY-MM-DD")
    p.add_argument("--jax", action="store_true")
    for s in (b, p):
        s.add_argument("--no-moneypuck", action="store_true", help="use NHL API data only")
        s.add_argument("--moneypuck-csv", help="path to a manually downloaded MoneyPuck all_teams.csv")
    sub.add_parser("benchmark", help="Monte Carlo runtime and convergence study")
    sub.add_parser("test", help="offline end-to-end test on a synthetic league")
    args = parser.parse_args()

    config.make_folders()
    if getattr(args, "no_moneypuck", False):
        config.USE_MONEYPUCK = False
    if getattr(args, "moneypuck_csv", None):
        config.MONEYPUCK_CSV = args.moneypuck_csv
    if getattr(args, "first_season", None):
        first = max(args.first_season, config.FIRST_SUPPORTED_SEASON)
        config.SEASONS = list(range(first, config.SEASONS[-1] + 1))
        config.TRAIN_SEASONS = list(range(first, config.VALIDATION_SEASON))
        if first < config.THREE_ON_THREE_OT_FROM:
            print(f"Note: seasons before {config.THREE_ON_THREE_OT_FROM}-{config.THREE_ON_THREE_OT_FROM + 1} "
                  "used 4-on-4 overtime; the OT engine is still calibrated on 3-on-3 seasons only.")
    if args.command == "backtest":
        cmd_backtest(args.jax, args.sims, args.offline, args.refresh_moneypuck)
    elif args.command == "predict":
        cmd_predict(args.date, "jax" if args.jax else "numpy")
    elif args.command == "benchmark":
        cmd_benchmark()
    elif args.command == "test":
        cmd_test()
    else:
        cmd_interactive()


def cmd_interactive():
    """Plain `python icepredict.py`: ask for a date, predict it, repeat."""
    print("IcePredict - NHL game predictions\n")
    if not (config.RESULTS / "model_params.json").exists():
        print("The models have not been trained yet. The first training run downloads every NHL\n"
              "game since 2015 and MoneyPuck data, then fits all models (about 30-60 minutes;\n"
              "later runs are much faster because everything is cached).")
        if input("Train now? [y/n] ").strip().lower() not in {"y", "yes"}:
            print("OK. Run `python icepredict.py backtest` when you are ready.")
            return
        cmd_backtest()
        print()
    while True:
        text = input("Enter a game date (YYYY-MM-DD), or press Enter to quit: ").strip()
        if not text:
            break
        try:
            cmd_predict(text)
        except (requests.RequestException, ValueError) as error:
            print(f"Could not predict {text}: {error}")
        print()


if __name__ == "__main__":
    main()
