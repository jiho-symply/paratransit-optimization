from pathlib import Path
import json
import math
import random

import pandas as pd
import numpy as np
import gurobipy as gp
from gurobipy import GRB

# ==========================================================
# Hard-coded project settings
# ==========================================================

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "processed" / "special_vehicle_demands.csv"
OUTPUT_ROOT = ROOT / "outputs"
OUT_DIR = OUTPUT_ROOT / "model_runs" / "min_fleet_30min"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
N_SCENARIOS = 4
TARGET_DATE = None  # e.g. "2024-05-07". If None, median-demand date is selected.
TARGET_SERVICE_DAY_TYPE = "regular_weekday"  # regular_weekday, weekend_nonholiday, public_holiday

BUCKET_MIN = 30
DAY_BUCKETS = 1440 // BUCKET_MIN
MAX_WAIT_MIN = 120
MAX_WAIT_BUCKETS = MAX_WAIT_MIN // BUCKET_MIN
RELOCATION_LIMIT_PER_BUCKET = BUCKET_MIN // 10

# Holiday-aware sampling. Season/school strata can be switched on later if needed.
USE_SERVICE_DAY_TYPE_STRATUM = True
USE_SEASON_STRATUM = False
USE_SCHOOL_PERIOD_STRATUM = False

TIME_LIMIT_SEC = 1e100
MIP_GAP = 0.01
THREADS = 16
WAIT_TIE_BREAK_WEIGHT = 1e-6
WRITE_LP = False

YEAR_START = pd.Timestamp("2024-01-01")
YEAR_END = pd.Timestamp("2025-01-01")

PUBLIC_HOLIDAYS_BY_YEAR = {
    2024: {
        "2024-01-01",
        "2024-02-09", "2024-02-10", "2024-02-11", "2024-02-12",
        "2024-03-01",
        "2024-04-10",
        "2024-05-05", "2024-05-06",
        "2024-05-15",
        "2024-06-06",
        "2024-08-15",
        "2024-09-16", "2024-09-17", "2024-09-18",
        "2024-10-03",
        "2024-10-09",
        "2024-12-25",
    }
}
PUBLIC_HOLIDAYS = set().union(*PUBLIC_HOLIDAYS_BY_YEAR.values())

VACATION_RANGES = [
    (pd.Timestamp("2024-01-01"), pd.Timestamp("2024-02-29")),
    (pd.Timestamp("2024-07-20"), pd.Timestamp("2024-08-31")),
    (pd.Timestamp("2024-12-20"), pd.Timestamp("2024-12-31")),
]

SEOUL_GU = [
    "강남구", "강동구", "강북구", "강서구", "관악구",
    "광진구", "구로구", "금천구", "노원구", "도봉구",
    "동대문구", "동작구", "마포구", "서대문구", "서초구",
    "성동구", "성북구", "송파구", "양천구", "영등포구",
    "용산구", "은평구", "종로구", "중구", "중랑구",
]

# Neighbor-only relocation set A^R.
ADJ = {
    "강남구": ["서초구", "송파구", "성동구"],
    "강동구": ["송파구", "광진구"],
    "강북구": ["도봉구", "노원구", "성북구"],
    "강서구": ["양천구", "영등포구", "마포구"],
    "관악구": ["동작구", "서초구", "금천구", "구로구"],
    "광진구": ["성동구", "동대문구", "중랑구", "송파구", "강동구"],
    "구로구": ["양천구", "영등포구", "금천구", "관악구"],
    "금천구": ["구로구", "관악구"],
    "노원구": ["도봉구", "강북구", "성북구", "중랑구"],
    "도봉구": ["강북구", "노원구"],
    "동대문구": ["종로구", "중구", "성동구", "광진구", "중랑구", "성북구"],
    "동작구": ["영등포구", "용산구", "서초구", "관악구"],
    "마포구": ["은평구", "서대문구", "용산구", "영등포구", "강서구"],
    "서대문구": ["은평구", "종로구", "중구", "용산구", "마포구"],
    "서초구": ["강남구", "동작구", "관악구", "용산구", "송파구"],
    "성동구": ["중구", "용산구", "동대문구", "광진구", "강남구"],
    "성북구": ["종로구", "동대문구", "중랑구", "노원구", "강북구"],
    "송파구": ["강남구", "서초구", "강동구", "광진구"],
    "양천구": ["강서구", "영등포구", "구로구"],
    "영등포구": ["마포구", "용산구", "동작구", "구로구", "양천구", "강서구"],
    "용산구": ["중구", "종로구", "서대문구", "마포구", "영등포구", "동작구", "서초구", "성동구"],
    "은평구": ["종로구", "서대문구", "마포구"],
    "종로구": ["중구", "용산구", "서대문구", "은평구", "성북구", "동대문구"],
    "중구": ["종로구", "용산구", "성동구", "동대문구", "서대문구"],
    "중랑구": ["동대문구", "광진구", "노원구", "성북구"],
}
for i, neighs in list(ADJ.items()):
    for j in neighs:
        ADJ.setdefault(j, [])
        if i not in ADJ[j]:
            ADJ[j].append(i)
A_R = sorted((i, j) for i in SEOUL_GU for j in ADJ[i] if i != j)

# ==========================================================
# Date strata helpers
# ==========================================================

def season_of_month(m: int) -> str:
    if m in (3, 4, 5):
        return "spring"
    if m in (6, 7, 8):
        return "summer"
    if m in (9, 10, 11):
        return "fall"
    return "winter"


def school_period_of_date(d: pd.Timestamp) -> str:
    for start, end in VACATION_RANGES:
        if start <= d <= end:
            return "vacation"
    return "semester"


def service_day_type_of_date(d: pd.Timestamp) -> str:
    d = pd.Timestamp(d).normalize()
    if d.strftime("%Y-%m-%d") in PUBLIC_HOLIDAYS:
        return "public_holiday"
    if d.dayofweek >= 5:
        return "weekend_nonholiday"
    return "regular_weekday"


def add_strata_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["scenario_start_time"] = pd.to_datetime(df["scenario_start_time"])
    df["scenario_end_time"] = pd.to_datetime(df["scenario_end_time"])
    df["request_time"] = pd.to_datetime(df["request_time"])
    df["requested_time"] = pd.to_datetime(df["requested_time"])
    df["service_duration_min"] = pd.to_numeric(df["service_duration_min"], errors="coerce")

    df["scenario_date"] = df["scenario_start_time"].dt.normalize()
    df["scenario_date_str"] = df["scenario_date"].dt.strftime("%Y-%m-%d")
    df["day_type"] = np.where(df["scenario_date"].dt.dayofweek <= 4, "weekday", "weekend")
    df["is_public_holiday"] = df["scenario_date_str"].isin(PUBLIC_HOLIDAYS).astype(int)
    df["service_day_type"] = df["scenario_date"].map(service_day_type_of_date)
    df["season"] = df["scenario_date"].dt.month.map(season_of_month)
    df["school_period"] = df["scenario_date"].map(school_period_of_date)
    return df


def bucket_index(ts: pd.Timestamp, day: str) -> int:
    day_start = pd.Timestamp(day)
    minutes = (pd.Timestamp(ts) - day_start).total_seconds() / 60.0
    b = int(math.floor(minutes / BUCKET_MIN))
    return max(0, min(DAY_BUCKETS - 1, b))


def duration_bucket(minutes: float) -> int:
    if pd.isna(minutes):
        raise ValueError("service_duration_min is missing")
    return max(1, int(math.ceil(float(minutes) / BUCKET_MIN)))


def weighted_mean_duration(classes: list[dict]) -> float:
    total = sum(c["count"] for c in classes)
    if total == 0:
        return 0.0
    return sum(c["count"] * c["duration"] * BUCKET_MIN for c in classes) / total

# ==========================================================
# Sampling
# ==========================================================

def choose_target_date(df: pd.DataFrame) -> str:
    if TARGET_DATE is not None:
        return TARGET_DATE

    daily = (
        df.groupby(["scenario_date_str", "service_day_type"], as_index=False)
        .size()
        .rename(columns={"size": "total_count"})
    )
    pool = daily[daily["service_day_type"].eq(TARGET_SERVICE_DAY_TYPE)].copy()
    if pool.empty:
        raise ValueError(f"No dates found for TARGET_SERVICE_DAY_TYPE={TARGET_SERVICE_DAY_TYPE}")

    med = pool["total_count"].median()
    pool["abs_to_median"] = (pool["total_count"] - med).abs()
    return str(pool.sort_values(["abs_to_median", "scenario_date_str"]).iloc[0]["scenario_date_str"])


def sample_immediate_scenario_dates(df: pd.DataFrame, target_date: str) -> list[str]:
    target_rows = df[df["scenario_date_str"].eq(target_date)]
    if target_rows.empty:
        raise ValueError(f"target_date={target_date} not found")

    target_service_day_type = target_rows["service_day_type"].iloc[0]
    target_season = target_rows["season"].iloc[0]
    target_school = target_rows["school_period"].iloc[0]

    daily = df.groupby(["scenario_date_str", "service_day_type", "season", "school_period"], as_index=False).size()
    pool = daily.copy()

    if USE_SERVICE_DAY_TYPE_STRATUM:
        pool = pool[pool["service_day_type"].eq(target_service_day_type)]
    if USE_SEASON_STRATUM:
        pool = pool[pool["season"].eq(target_season)]
    if USE_SCHOOL_PERIOD_STRATUM:
        pool = pool[pool["school_period"].eq(target_school)]

    pool_dates = sorted(pool["scenario_date_str"].astype(str).unique().tolist())
    pool_dates = [d for d in pool_dates if d != target_date]
    if not pool_dates:
        raise ValueError("No scenario dates available after stratification")

    rng = random.Random(RANDOM_SEED)
    if len(pool_dates) >= N_SCENARIOS:
        return rng.sample(pool_dates, N_SCENARIOS)
    return [rng.choice(pool_dates) for _ in range(N_SCENARIOS)]


def aggregate_advance(df: pd.DataFrame, target_date: str) -> list[dict]:
    rows = df[(df["scenario_date_str"].eq(target_date)) & (df["call_type"].eq("advance"))].copy()
    if rows.empty:
        return []

    release_times = []
    for _, r in rows.iterrows():
        requested = pd.Timestamp(r["requested_time"])
        actual = pd.Timestamp(r["scenario_start_time"])
        pulled = r.get("advance_pulled_forward", 0)
        pulled = 0 if pd.isna(pulled) else int(pulled)
        if pulled == 1 and actual < requested:
            release_times.append(actual)
        else:
            release_times.append(requested)
    rows["release_bucket"] = [bucket_index(ts, target_date) for ts in release_times]
    rows["duration_bucket"] = rows["service_duration_min"].map(duration_bucket)

    g = (
        rows.groupby(["origin_gu", "dest_gu", "release_bucket", "duration_bucket"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )
    return [
        {
            "origin": r.origin_gu,
            "dest": r.dest_gu,
            "release": int(r.release_bucket),
            "duration": int(r.duration_bucket),
            "count": int(r["count"]),
        }
        for _, r in g.iterrows()
    ]


def aggregate_immediate(df: pd.DataFrame, scenario_date: str) -> list[dict]:
    rows = df[(df["scenario_date_str"].eq(scenario_date)) & (df["call_type"].eq("immediate"))].copy()
    if rows.empty:
        return []

    rows["release_bucket"] = rows["request_time"].map(lambda x: bucket_index(pd.Timestamp(x), scenario_date))
    rows["duration_bucket"] = rows["service_duration_min"].map(duration_bucket)

    g = (
        rows.groupby(["origin_gu", "dest_gu", "release_bucket", "duration_bucket"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )
    return [
        {
            "origin": r.origin_gu,
            "dest": r.dest_gu,
            "release": int(r.release_bucket),
            "duration": int(r.duration_bucket),
            "count": int(r["count"]),
        }
        for _, r in g.iterrows()
    ]


def sampled_vehicle_occupancy_summary(df: pd.DataFrame, target_date: str, scenario_dates: list[str]) -> pd.DataFrame:
    rows = []
    groups = [
        ("known_advance_target_date", df[df["scenario_date_str"].eq(target_date) & df["call_type"].eq("advance")]),
        ("all_sampled_immediate_scenarios", df[df["scenario_date_str"].isin(scenario_dates) & df["call_type"].eq("immediate")]),
        ("all_sampled_demands", df[(df["scenario_date_str"].eq(target_date) & df["call_type"].eq("advance")) | (df["scenario_date_str"].isin(scenario_dates) & df["call_type"].eq("immediate"))]),
    ]
    for name, g in groups:
        x = g["service_duration_min"].dropna()
        rows.append({
            "group": name,
            "count": int(len(x)),
            "mean_service_duration_min": float(x.mean()) if len(x) else 0.0,
            "median_service_duration_min": float(x.median()) if len(x) else 0.0,
            "p95_service_duration_min": float(x.quantile(0.95)) if len(x) else 0.0,
            "max_service_duration_min": float(x.max()) if len(x) else 0.0,
        })
    return pd.DataFrame(rows)

# ==========================================================
# Model construction
# ==========================================================

def add_to_dict_expr(d: dict, key: tuple, val):
    if key not in d:
        d[key] = gp.LinExpr()
    d[key] += val


def safe_attr(model, attr_name):
    try:
        val = model.getAttr(attr_name)
        if isinstance(val, (int, float)):
            if math.isinf(val) or math.isnan(val):
                return None
            return float(val)
        return val
    except Exception:
        return None


def status_name(status_code):
    names = {
        GRB.OPTIMAL: "OPTIMAL",
        GRB.TIME_LIMIT: "TIME_LIMIT",
        GRB.INFEASIBLE: "INFEASIBLE",
        GRB.INF_OR_UNBD: "INF_OR_UNBD",
        GRB.UNBOUNDED: "UNBOUNDED",
        GRB.INTERRUPTED: "INTERRUPTED",
        GRB.NUMERIC: "NUMERIC",
        GRB.SUBOPTIMAL: "SUBOPTIMAL",
    }
    return names.get(status_code, str(status_code))


def solve_model(advance_classes: list[dict], immediate_by_scenario: dict[int, list[dict]], scenario_dates: list[str], occupancy_df: pd.DataFrame):
    max_dur = 1
    for c in advance_classes:
        max_dur = max(max_dur, c["duration"])
    for classes in immediate_by_scenario.values():
        for c in classes:
            max_dur = max(max_dur, c["duration"])
    EXT_H = DAY_BUCKETS + max_dur + 1

    m = gp.Model("paratransit_min_fleet_10min_maxwait")
    m.Params.TimeLimit = TIME_LIMIT_SEC
    m.Params.MIPGap = MIP_GAP
    m.Params.Threads = THREADS

    n = m.addVars(SEOUL_GU, vtype=GRB.INTEGER, lb=0, name="x0")

    # avail and idle are state variables. They are relaxed to continuous,
    # while x0, relocation, and service-start variables remain integer.
    v = {}
    hold = {}
    e = {}
    y = {}

    for k in immediate_by_scenario:
        for i in SEOUL_GU:
            for t in range(EXT_H + 1):
                v[k, i, t] = m.addVar(vtype=GRB.CONTINUOUS, lb=0, name=f"avail[{k},{i},{t}]")
            for t in range(EXT_H):
                hold[k, i, t] = m.addVar(vtype=GRB.CONTINUOUS, lb=0, name=f"idle[{k},{i},{t}]")
        for (i, j) in A_R:
            for t in range(DAY_BUCKETS):
                e[k, i, j, t] = m.addVar(vtype=GRB.INTEGER, lb=0, name=f"reloc[{k},{i},{j},{t}]")

    y_feasible = {}
    for k, classes in immediate_by_scenario.items():
        for c_idx, c in enumerate(classes):
            latest = min(c["release"] + MAX_WAIT_BUCKETS, DAY_BUCKETS - 1)
            feasible_starts = list(range(c["release"], latest + 1))
            if not feasible_starts:
                raise ValueError(f"No feasible service start for scenario={k}, class={c}")
            y_feasible[k, c_idx] = feasible_starts
            for u in feasible_starts:
                y[k, c_idx, u] = m.addVar(vtype=GRB.INTEGER, lb=0, name=f"serve_immediate[{k},{c_idx},{u}]")

    m.update()

    for k in immediate_by_scenario:
        for i in SEOUL_GU:
            m.addConstr(v[k, i, 0] == n[i], name=f"initial_avail[{k},{i}]")

    wait_expr = gp.LinExpr()
    for k, classes in immediate_by_scenario.items():
        for c_idx, c in enumerate(classes):
            m.addConstr(
                gp.quicksum(y[k, c_idx, u] for u in y_feasible[k, c_idx]) == c["count"],
                name=f"all_immediate_served_within_120min[{k},{c_idx}]",
            )
            for u in y_feasible[k, c_idx]:
                wait_expr += (u - c["release"]) * y[k, c_idx, u]

    reloc_expr = gp.LinExpr()
    for k in immediate_by_scenario:
        for t in range(DAY_BUCKETS):
            expr = gp.quicksum(e[k, i, j, t] for (i, j) in A_R)
            m.addConstr(expr <= RELOCATION_LIMIT_PER_BUCKET, name=f"reloc_limit_1_per_bucket[{k},{t}]")
            reloc_expr += expr
            for i in SEOUL_GU:
                m.addConstr(
                    gp.quicksum(e[k, i, j, t] for j in ADJ[i]) <= v[k, i, t],
                    name=f"reloc_out_pre_avail[{k},{i},{t}]",
                )

    adv_out = {}
    adv_comp = {}
    for c in advance_classes:
        add_to_dict_expr(adv_out, (c["origin"], c["release"]), c["count"])
        add_to_dict_expr(adv_comp, (c["dest"], c["release"] + c["duration"]), c["count"])

    imm_out = {k: {} for k in immediate_by_scenario}
    imm_comp = {k: {} for k in immediate_by_scenario}
    for k, classes in immediate_by_scenario.items():
        for c_idx, c in enumerate(classes):
            for u in y_feasible[k, c_idx]:
                var = y[k, c_idx, u]
                add_to_dict_expr(imm_out[k], (c["origin"], u), var)
                add_to_dict_expr(imm_comp[k], (c["dest"], u + c["duration"]), var)

    for k in immediate_by_scenario:
        for t in range(EXT_H):
            for i in SEOUL_GU:
                reloc_out = gp.LinExpr()
                reloc_in = gp.LinExpr()
                if t < DAY_BUCKETS:
                    reloc_out = gp.quicksum(e[k, i, j, t] for j in ADJ[i])
                    reloc_in = gp.quicksum(e[k, j, i, t] for j in ADJ[i])

                service_out = gp.LinExpr()
                service_out += adv_out.get((i, t), 0)
                service_out += imm_out[k].get((i, t), 0)

                completion_next = gp.LinExpr()
                completion_next += adv_comp.get((i, t + 1), 0)
                completion_next += imm_comp[k].get((i, t + 1), 0)

                m.addConstr(
                    v[k, i, t] - reloc_out + reloc_in == hold[k, i, t] + service_out,
                    name=f"bucket_balance[{k},{i},{t}]",
                )
                m.addConstr(
                    v[k, i, t + 1] == hold[k, i, t] + completion_next,
                    name=f"next_avail[{k},{i},{t+1}]",
                )

    fleet_expr = gp.quicksum(n[i] for i in SEOUL_GU)

    if WRITE_LP:
        m.write(str(OUT_DIR / "min_fleet_10min_model.lp"))

    # Pass 1: fleet count first.
    m.ModelSense = GRB.MINIMIZE
    m.setObjective(fleet_expr, GRB.MINIMIZE)
    m.Params.MIPGap = 0.0
    m.Params.MIPGapAbs = 0.5
    m.optimize()

    if m.Status in (GRB.INFEASIBLE, GRB.INF_OR_UNBD):
        m.computeIIS()
        m.write(str(OUT_DIR / "min_fleet_10min_model_iis.ilp"))
        raise RuntimeError("Model is infeasible. IIS written to min_fleet_10min_model_iis.ilp")
    if m.SolCount == 0:
        raise RuntimeError(f"No feasible solution found in fleet pass. status={status_name(m.Status)}")

    fleet_pass_summary = {
        "status": int(m.Status),
        "status_name": status_name(m.Status),
        "objective_value": safe_attr(m, "ObjVal"),
        "objective_bound": safe_attr(m, "ObjBound"),
        "mip_gap": safe_attr(m, "MIPGap"),
        "runtime_sec": safe_attr(m, "Runtime"),
        "node_count": safe_attr(m, "NodeCount"),
    }

    fleet_star = int(round(sum(n[i].X for i in SEOUL_GU)))
    m.addConstr(fleet_expr == fleet_star, name="fix_minimum_fleet")

    # Pass 2: with minimum fleet fixed, minimize relocation count.
    # Wait is only a tiny tie-breaker; the hard 120-minute max wait is already enforced by feasible y windows.
    secondary_expr = reloc_expr + WAIT_TIE_BREAK_WEIGHT * wait_expr
    m.setObjective(secondary_expr, GRB.MINIMIZE)
    m.Params.MIPGap = MIP_GAP
    m.Params.MIPGapAbs = 1e-10
    m.Params.TimeLimit = TIME_LIMIT_SEC
    m.optimize()

    if m.Status in (GRB.INFEASIBLE, GRB.INF_OR_UNBD):
        m.computeIIS()
        m.write(str(OUT_DIR / "min_fleet_10min_second_pass_iis.ilp"))
        raise RuntimeError("Second-pass model is infeasible. IIS written to min_fleet_10min_second_pass_iis.ilp")
    if m.SolCount == 0:
        raise RuntimeError(f"No feasible solution found in second pass. status={status_name(m.Status)}")

    secondary_pass_summary = {
        "status": int(m.Status),
        "status_name": status_name(m.Status),
        "objective_value": safe_attr(m, "ObjVal"),
        "objective_bound": safe_attr(m, "ObjBound"),
        "mip_gap": safe_attr(m, "MIPGap"),
        "runtime_sec": safe_attr(m, "Runtime"),
        "node_count": safe_attr(m, "NodeCount"),
    }

    allocation = pd.DataFrame({
        "origin_gu": SEOUL_GU,
        "initial_vehicle_count": [int(round(n[i].X)) for i in SEOUL_GU],
    }).sort_values("initial_vehicle_count", ascending=False)
    allocation.to_csv(OUT_DIR / "initial_allocation.csv", index=False, encoding="utf-8-sig")

    scenario_df = pd.DataFrame({
        "scenario_id": list(range(len(scenario_dates))),
        "immediate_scenario_date": scenario_dates,
        "immediate_class_count": [len(immediate_by_scenario[k]) for k in range(len(scenario_dates))],
        "immediate_total_count": [sum(c["count"] for c in immediate_by_scenario[k]) for k in range(len(scenario_dates))],
        "bucket_minutes": BUCKET_MIN,
    })
    scenario_df.to_csv(OUT_DIR / "scenario_dates.csv", index=False, encoding="utf-8-sig")

    reloc_rows = []
    for k in immediate_by_scenario:
        for (i, j) in A_R:
            for t in range(DAY_BUCKETS):
                val = int(round(e[k, i, j, t].X))
                if val > 0:
                    reloc_rows.append({
                        "scenario_id": k,
                        "time_bucket": t,
                        "minute_start": t * BUCKET_MIN,
                        "from_gu": i,
                        "to_gu": j,
                        "relocation_count": val,
                    })
    pd.DataFrame(reloc_rows).to_csv(OUT_DIR / "relocation_solution.csv", index=False, encoding="utf-8-sig")

    delay_rows = []
    for k, classes in immediate_by_scenario.items():
        served_total = 0
        wait_bucket_total = 0.0
        max_wait_bucket = 0
        for c_idx, c in enumerate(classes):
            for u in y_feasible[k, c_idx]:
                val = int(round(y[k, c_idx, u].X))
                if val > 0:
                    served_total += val
                    wb = u - c["release"]
                    wait_bucket_total += wb * val
                    max_wait_bucket = max(max_wait_bucket, wb)
        delay_rows.append({
            "scenario_id": k,
            "immediate_scenario_date": scenario_dates[k],
            "served_immediate_total": served_total,
            "average_wait_buckets": wait_bucket_total / served_total if served_total else 0.0,
            "average_wait_minutes": BUCKET_MIN * wait_bucket_total / served_total if served_total else 0.0,
            "max_wait_buckets": max_wait_bucket,
            "max_wait_minutes": BUCKET_MIN * max_wait_bucket,
        })
    pd.DataFrame(delay_rows).to_csv(OUT_DIR / "immediate_delay_summary.csv", index=False, encoding="utf-8-sig")

    occupancy_df.to_csv(OUT_DIR / "sampled_vehicle_occupancy_summary.csv", index=False, encoding="utf-8-sig")

    total_relocations = int(round(sum(e[k, i, j, t].X for k in immediate_by_scenario for (i, j) in A_R for t in range(DAY_BUCKETS))))
    total_wait_buckets = 0.0
    total_immediate_served = 0
    max_wait_buckets = 0
    for k, classes in immediate_by_scenario.items():
        for c_idx, c in enumerate(classes):
            for u in y_feasible[k, c_idx]:
                val = int(round(y[k, c_idx, u].X))
                total_immediate_served += val
                wb = u - c["release"]
                total_wait_buckets += wb * val
                if val > 0:
                    max_wait_buckets = max(max_wait_buckets, wb)

    summary = {
        "solve_type": "sequential_lexicographic_fleet_then_relocation",
        "fleet_pass": fleet_pass_summary,
        "secondary_pass": secondary_pass_summary,
        "total_fleet": fleet_star,
        "bucket_minutes": BUCKET_MIN,
        "day_buckets": DAY_BUCKETS,
        "max_wait_minutes_constraint": MAX_WAIT_MIN,
        "max_wait_buckets_constraint": MAX_WAIT_BUCKETS,
        "observed_max_wait_minutes": BUCKET_MIN * max_wait_buckets,
        "average_wait_buckets_over_all_immediate": total_wait_buckets / total_immediate_served if total_immediate_served else 0.0,
        "average_wait_minutes_over_all_immediate": BUCKET_MIN * total_wait_buckets / total_immediate_served if total_immediate_served else 0.0,
        "total_relocations_all_scenarios": total_relocations,
        "relocation_limit_per_bucket": RELOCATION_LIMIT_PER_BUCKET,
        "threads": THREADS,
        "state_variable_vtype": "continuous",
        "service_variable_vtype": "integer",
        "relocation_variable_vtype": "integer",
        "neighbor_arc_count": len(A_R),
        "extended_vehicle_flow_buckets": EXT_H,
        "advance_class_count": len(advance_classes),
        "advance_total_count": int(sum(c["count"] for c in advance_classes)),
        "scenario_dates": scenario_dates,
        "scenario_count": len(scenario_dates),
        "immediate_total_by_scenario": [int(sum(c["count"] for c in immediate_by_scenario[k])) for k in range(len(scenario_dates))],
        "bucketized_mean_vehicle_occupancy_min_advance_classes": weighted_mean_duration(advance_classes),
        "bucketized_mean_vehicle_occupancy_min_immediate_by_scenario": {
            str(k): weighted_mean_duration(immediate_by_scenario[k]) for k in immediate_by_scenario
        },
        "outputs": {
            "initial_allocation": str(OUT_DIR / "initial_allocation.csv"),
            "scenario_dates": str(OUT_DIR / "scenario_dates.csv"),
            "relocation_solution": str(OUT_DIR / "relocation_solution.csv"),
            "immediate_delay_summary": str(OUT_DIR / "immediate_delay_summary.csv"),
            "sampled_vehicle_occupancy_summary": str(OUT_DIR / "sampled_vehicle_occupancy_summary.csv"),
        },
    }
    with (OUT_DIR / "model_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary

# ==========================================================
# Main
# ==========================================================

def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError(DATA_FILE)

    df = pd.read_csv(DATA_FILE, encoding="utf-8-sig", low_memory=False)
    df = add_strata_columns(df)
    df = df[(df["scenario_start_time"] >= YEAR_START) & (df["scenario_start_time"] < YEAR_END)].copy()

    target_date = choose_target_date(df)
    scenario_dates = sample_immediate_scenario_dates(df, target_date)

    advance_classes = aggregate_advance(df, target_date)
    immediate_by_scenario = {k: aggregate_immediate(df, d) for k, d in enumerate(scenario_dates)}
    occupancy_df = sampled_vehicle_occupancy_summary(df, target_date, scenario_dates)

    target_rows = df[df["scenario_date_str"].eq(target_date)]
    sampling_summary = {
        "target_date_for_known_advance": target_date,
        "target_service_day_type": target_rows["service_day_type"].iloc[0],
        "target_day_type": target_rows["day_type"].iloc[0],
        "target_season": target_rows["season"].iloc[0],
        "target_school_period": target_rows["school_period"].iloc[0],
        "stratification_used": {
            "service_day_type": USE_SERVICE_DAY_TYPE_STRATUM,
            "season": USE_SEASON_STRATUM,
            "school_period": USE_SCHOOL_PERIOD_STRATUM,
        },
        "bucket_minutes": BUCKET_MIN,
        "max_wait_minutes": MAX_WAIT_MIN,
        "relocation_limit_per_bucket": RELOCATION_LIMIT_PER_BUCKET,
        "threads": THREADS,
        "state_variable_vtype": "continuous",
        "service_variable_vtype": "integer",
        "relocation_variable_vtype": "integer",
        "advance_class_count": len(advance_classes),
        "advance_total_count": int(sum(c["count"] for c in advance_classes)),
        "immediate_scenario_dates": scenario_dates,
        "immediate_total_by_scenario": [int(sum(c["count"] for c in immediate_by_scenario[k])) for k in range(len(scenario_dates))],
        "vehicle_occupancy_summary": occupancy_df.to_dict(orient="records"),
    }
    with (OUT_DIR / "sampling_summary.json").open("w", encoding="utf-8") as f:
        json.dump(sampling_summary, f, ensure_ascii=False, indent=2)

    print("Sampling summary:")
    print(json.dumps(sampling_summary, ensure_ascii=False, indent=2))

    solve_model(advance_classes, immediate_by_scenario, scenario_dates, occupancy_df)


if __name__ == "__main__":
    main()
