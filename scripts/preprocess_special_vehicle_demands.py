from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# Hardcoded project paths
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data" / "raw" / "서울시설공단_장애인콜택시 탑승내역_20241231.csv"
OUT_DIR = ROOT / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = OUT_DIR / "preprocess_validation.log"


# ============================================================
# Hardcoded business rules
# ============================================================

SEOUL_GU = {
    "강남구", "강동구", "강북구", "강서구", "관악구",
    "광진구", "구로구", "금천구", "노원구", "도봉구",
    "동대문구", "동작구", "마포구", "서대문구", "서초구",
    "성동구", "성북구", "송파구", "양천구", "영등포구",
    "용산구", "은평구", "종로구", "중구", "중랑구",
}

# "중구"처럼 서울에도 있고 타 시도에도 있는 구 이름의 오류를 줄이기 위한 최소 blacklist.
NON_SEOUL_DONG_BY_GU = {
    "중구": {
        "영종동", "용유동", "연안동", "율목동", "북성동", "신흥동",
        "동인천동", "신포동", "운서동", "도원동", "만석동", "개항동",
    }
}

ADVANCE_SLOT_HOURS = {7, 8, 10}
ADVANCE_LEAD_MAX_MIN = 1450.0          # 24h + 10m tolerance
ADVANCE_SLOT_MINUTE_MAX = 10           # 07:00~07:10, 08:00~08:10, 10:00~10:10 인정
PULLED_FORWARD_MIN = 10.0              # 예약보다 10분 이상 빠르면 앞당김 flag
ADVANCE_NEAR_CANCEL_MIN = 60.0         # 전일접수 취소/배차가 예약시각 60분 이내면 수요로 포함

MIN_SERVICE_DURATION_MIN = 1.0
MAX_SERVICE_DURATION_MIN = 240.0

IMMEDIATE_CANCEL_MIN = 5.0             # 접수 후 5분 이내 바로콜 취소는 즉시취소로 제외
IMMEDIATE_LONG_WAIT_CANCEL_MIN = 30.0  # 접수 후 30분 이상 기다린 바로콜 취소는 수요로 포함

YEAR_START = pd.Timestamp("2024-01-01")
YEAR_END = pd.Timestamp("2025-01-01")


# ============================================================
# Small utilities
# ============================================================

def log(msg: str) -> None:
    print(msg)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(msg + "\n")


def clean_str(s: pd.Series) -> pd.Series:
    x = s.astype("string").str.strip()
    return x.mask(x.isin(["", "nan", "NaN", "None", "null", "NULL"]))


def json_safe(x):
    if isinstance(x, dict):
        return {str(k): json_safe(v) for k, v in x.items()}
    if isinstance(x, list):
        return [json_safe(v) for v in x]
    if isinstance(x, tuple):
        return [json_safe(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return None if np.isnan(x) else float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if pd.isna(x):
        return None
    return x


def pct_summary(s: pd.Series) -> dict:
    x = pd.to_numeric(s, errors="coerce").dropna()
    if len(x) == 0:
        return {"count": 0}
    q = x.quantile([0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99])
    return {
        "count": int(len(x)),
        "min": float(x.min()),
        "p01": float(q.loc[0.01]),
        "p05": float(q.loc[0.05]),
        "p25": float(q.loc[0.25]),
        "median": float(q.loc[0.50]),
        "p75": float(q.loc[0.75]),
        "p95": float(q.loc[0.95]),
        "p99": float(q.loc[0.99]),
        "max": float(x.max()),
        "mean": float(x.mean()),
    }


def non_seoul_dong_mask(gu: pd.Series, dong: pd.Series) -> pd.Series:
    mask = pd.Series(False, index=gu.index)
    for g, bad_dongs in NON_SEOUL_DONG_BY_GU.items():
        mask |= gu.eq(g) & dong.isin(bad_dongs)
    return mask


def fill_cancel_duration(cancels: pd.DataFrame, completed: pd.DataFrame) -> pd.DataFrame:
    """취소건의 차량 점유시간을 완료건 중앙값으로 대체한다."""
    cancels = cancels.copy().reset_index(drop=True)
    cancels["service_duration_min"] = np.nan
    cancels["service_duration_source"] = ""

    rules = [
        (["출발구", "목적구", "scenario_hour", "call_type"], "imputed_origin_dest_hour_call_type_median"),
        (["출발구", "목적구", "call_type"], "imputed_origin_dest_call_type_median"),
        (["출발구", "목적구"], "imputed_origin_dest_median"),
        (["출발구", "scenario_hour", "call_type"], "imputed_origin_hour_call_type_median"),
        (["출발구", "call_type"], "imputed_origin_call_type_median"),
        (["출발구"], "imputed_origin_median"),
        (["목적구"], "imputed_dest_median"),
        (["scenario_hour"], "imputed_hour_median"),
    ]

    for keys, source in rules:
        med = completed.groupby(keys, dropna=False)["service_duration_min"].median().reset_index()
        med = med.rename(columns={"service_duration_min": "median_duration"})
        tmp = cancels.merge(med, on=keys, how="left")

        fill = cancels["service_duration_min"].isna() & tmp["median_duration"].notna()
        cancels.loc[fill, "service_duration_min"] = tmp.loc[fill, "median_duration"].to_numpy()
        cancels.loc[fill, "service_duration_source"] = source

    fill = cancels["service_duration_min"].isna()
    cancels.loc[fill, "service_duration_min"] = float(completed["service_duration_min"].median())
    cancels.loc[fill, "service_duration_source"] = "imputed_global_median"

    return cancels


def make_advance_slot_counts(df: pd.DataFrame) -> pd.DataFrame:
    """전일접수 slot별 건수. df는 예정일시와 call_type을 가진다."""
    adv = df[df["call_type"].eq("advance")].copy()
    if len(adv) == 0:
        return pd.DataFrame(columns=["advance_slot_date", "advance_slot_hour", "accepted_reservation_count", "over_100"])

    adv["advance_slot_date"] = adv["예정일시"].dt.date.astype("string")
    adv["advance_slot_hour"] = adv["예정일시"].dt.hour
    out = (
        adv.groupby(["advance_slot_date", "advance_slot_hour"], dropna=False)
        .size()
        .reset_index(name="accepted_reservation_count")
        .sort_values(["advance_slot_date", "advance_slot_hour"])
    )
    out["over_100"] = out["accepted_reservation_count"] > 100
    return out


def write_report(summary: dict) -> None:
    lines = [
        "# Preprocessing validation report",
        "",
        f"## Status: `{summary['status']}`",
        "",
        "## Row counts",
        "",
    ]

    for k, v in summary["row_counts"].items():
        if isinstance(v, int):
            lines.append(f"- {k}: `{v:,}`")
        else:
            lines.append(f"- {k}: `{v}`")

    lines += ["", "## Advance slot capacity: all accepted advance calls", ""]
    for k, v in summary["advance_slot_capacity_all_accepted"].items():
        lines.append(f"- {k}: `{v}`")

    lines += ["", "## Advance slot capacity: final demand data", ""]
    for k, v in summary["advance_slot_capacity_final_demands"].items():
        lines.append(f"- {k}: `{v}`")

    lines += ["", "## Processed data quality", ""]
    for k, v in summary["processed_data_quality"].items():
        lines.append(f"- {k}: `{v}`")

    lines += [
        "",
        "## Output files",
        "",
        "- `special_vehicle_demands.csv`",
        "- `special_vehicle_completed_clean.csv`",
        "- `special_vehicle_cancel_included.csv`",
        "- `validation_summary.json`",
        "- `validation_advance_slot_counts.csv`",
        "- `validation_advance_slot_counts_final_demands.csv`",
        "- `validation_boundary_date_excluded.csv`",
        "- `validation_reservation_policy_issue_rows.csv`",
        "- `validation_schedule_issue_sample.csv`",
    ]

    (OUT_DIR / "validation_report.md").write_text("\n".join(lines), encoding="utf-8")


# ============================================================
# Main preprocessing
# ============================================================

def main() -> None:
    LOG_FILE.write_text("", encoding="utf-8")
    log("Start preprocessing")
    log(f"raw_file={RAW_FILE}")
    log(f"processed_dir={OUT_DIR}")

    cols = [
        "접수일시", "예정일시", "배차일시", "승차일시", "하차일시", "취소일시",
        "출발구", "출발동", "목적구", "목적동", "이용목적", "승차거리", "차량구분",
    ]

    df = pd.read_csv(RAW_FILE, encoding="utf-8-sig", usecols=cols, low_memory=False)
    raw_total = len(df)
    log(f"raw_total={raw_total:,}")

    for c in ["출발구", "출발동", "목적구", "목적동", "이용목적", "차량구분"]:
        df[c] = clean_str(df[c])

    for c in ["접수일시", "예정일시", "배차일시", "승차일시", "하차일시", "취소일시"]:
        df[c] = pd.to_datetime(clean_str(df[c]), errors="coerce")

    df["승차거리"] = pd.to_numeric(
        clean_str(df["승차거리"]).str.replace(",", "", regex=False),
        errors="coerce",
    )

    df["source_file"] = RAW_FILE.name
    df["original_row_number"] = np.arange(2, len(df) + 2)

    # ------------------------------------------------------------
    # 1. 특장차만 유지
    # ------------------------------------------------------------
    df = df[df["차량구분"].eq("특장차")].copy()
    special_rows = len(df)
    log(f"special_vehicle_rows={special_rows:,}")

    # ------------------------------------------------------------
    # 2. 서울 내부 이동만 유지
    # ------------------------------------------------------------
    origin_ok = df["출발구"].isin(SEOUL_GU)
    dest_ok = df["목적구"].isin(SEOUL_GU)
    origin_dong_bad = non_seoul_dong_mask(df["출발구"], df["출발동"])
    dest_dong_bad = non_seoul_dong_mask(df["목적구"], df["목적동"])
    regional_or_airport = df["이용목적"].fillna("").str.contains("광역|공항", regex=True)

    df["seoul_filter_reason"] = "seoul_internal"
    df.loc[~origin_ok, "seoul_filter_reason"] = "excluded_origin_not_seoul"
    df.loc[origin_ok & ~dest_ok, "seoul_filter_reason"] = "excluded_dest_not_seoul"
    df.loc[origin_ok & dest_ok & origin_dong_bad, "seoul_filter_reason"] = "excluded_origin_dong_not_seoul"
    df.loc[origin_ok & dest_ok & ~origin_dong_bad & dest_dong_bad, "seoul_filter_reason"] = "excluded_dest_dong_not_seoul"
    df.loc[
        origin_ok & dest_ok & ~origin_dong_bad & ~dest_dong_bad & regional_or_airport,
        "seoul_filter_reason",
    ] = "excluded_regional_or_airport_purpose"

    excluded_non_seoul = df[df["seoul_filter_reason"] != "seoul_internal"].copy()
    df = df[df["seoul_filter_reason"].eq("seoul_internal")].copy()
    seoul_internal_rows = len(df)
    log(f"seoul_internal_special_rows={seoul_internal_rows:,}")

    # ------------------------------------------------------------
    # 3. 전일접수/바로콜 구분
    # 전일접수: 예약* + 다음날 + 07/08/10시 slot + 24시간 window
    # ------------------------------------------------------------
    reservation_label = df["이용목적"].fillna("").str.startswith("예약")
    lead_min = (df["예정일시"] - df["접수일시"]).dt.total_seconds() / 60.0
    date_diff_days = (df["예정일시"].dt.normalize() - df["접수일시"].dt.normalize()).dt.days
    scheduled_hour = df["예정일시"].dt.hour
    scheduled_minute = df["예정일시"].dt.minute

    valid_advance = (
        reservation_label
        & df["접수일시"].notna()
        & df["예정일시"].notna()
        & scheduled_hour.isin(list(ADVANCE_SLOT_HOURS))
        & scheduled_minute.between(0, ADVANCE_SLOT_MINUTE_MAX, inclusive="both")
        & date_diff_days.eq(1)
        & lead_min.ge(0)
        & lead_min.le(ADVANCE_LEAD_MAX_MIN)
    )

    df["reservation_invalid_reason"] = ""
    df.loc[
        reservation_label & df["예정일시"].isna(),
        "reservation_invalid_reason",
    ] = "reservation_missing_scheduled_time"
    df.loc[
        reservation_label & df["접수일시"].isna(),
        "reservation_invalid_reason",
    ] = "reservation_missing_request_time"
    df.loc[
        reservation_label & df["예정일시"].notna() & ~scheduled_hour.isin(list(ADVANCE_SLOT_HOURS)),
        "reservation_invalid_reason",
    ] = "reservation_scheduled_hour_not_07_08_10"
    df.loc[
        reservation_label
        & scheduled_hour.isin(list(ADVANCE_SLOT_HOURS))
        & ~scheduled_minute.between(0, ADVANCE_SLOT_MINUTE_MAX, inclusive="both"),
        "reservation_invalid_reason",
    ] = "reservation_scheduled_minute_not_near_slot_start"
    df.loc[
        reservation_label
        & scheduled_hour.isin(list(ADVANCE_SLOT_HOURS))
        & scheduled_minute.between(0, ADVANCE_SLOT_MINUTE_MAX, inclusive="both")
        & ~date_diff_days.eq(1),
        "reservation_invalid_reason",
    ] = "reservation_not_next_day"
    df.loc[
        reservation_label & date_diff_days.eq(1) & lead_min.lt(0),
        "reservation_invalid_reason",
    ] = "reservation_scheduled_before_request"
    df.loc[
        reservation_label & date_diff_days.eq(1) & lead_min.gt(ADVANCE_LEAD_MAX_MIN),
        "reservation_invalid_reason",
    ] = "reservation_requested_before_24h_window"

    reservation_policy_issues = df[reservation_label & ~valid_advance].copy()
    log(f"reservation_policy_issue_rows_flagged={len(reservation_policy_issues):,}")

    df["call_type"] = "immediate"
    df.loc[valid_advance, "call_type"] = "advance"

    df["call_type_rule"] = "immediate_non_reservation_label"
    df.loc[valid_advance, "call_type_rule"] = "advance_reservation_next_day_07_08_10_within_24h_window"
    df.loc[reservation_label & ~valid_advance, "call_type_rule"] = "immediate_reservation_label_invalid_slot_or_window"

    df["requested_time"] = df["접수일시"]
    df.loc[valid_advance, "requested_time"] = df.loc[valid_advance, "예정일시"]

    # 예약시간보다 실제 배차/승차가 앞당겨진 경우: 전일접수로 유지하고 flag만 남김.
    dispatch_early_min = (df["예정일시"] - df["배차일시"]).dt.total_seconds() / 60.0
    pickup_early_min = (df["예정일시"] - df["승차일시"]).dt.total_seconds() / 60.0
    dispatch_early = df["배차일시"].notna() & dispatch_early_min.ge(PULLED_FORWARD_MIN)
    pickup_early = df["승차일시"].notna() & pickup_early_min.ge(PULLED_FORWARD_MIN)

    df["advance_pulled_forward"] = (
        df["call_type"].eq("advance") & (dispatch_early | pickup_early)
    ).astype(int)

    df["schedule_status"] = "immediate_no_schedule_used"
    df.loc[df["call_type"].eq("advance"), "schedule_status"] = "advance_normal"
    df.loc[reservation_label & ~valid_advance, "schedule_status"] = (
        df.loc[reservation_label & ~valid_advance, "reservation_invalid_reason"]
        .replace("", "reservation_invalid_treated_as_immediate")
    )
    df.loc[df["advance_pulled_forward"].eq(1), "schedule_status"] = (
        "advance_pulled_forward_actual_service_before_scheduled_time"
    )

    # ------------------------------------------------------------
    # 4. 완료건: 차량 점유시간 = 배차일시 -> 하차일시
    # ------------------------------------------------------------
    df["service_duration_min"] = (df["하차일시"] - df["배차일시"]).dt.total_seconds() / 60.0

    completed_ok = (
        df["배차일시"].notna()
        & df["하차일시"].notna()
        & df["service_duration_min"].between(MIN_SERVICE_DURATION_MIN, MAX_SERVICE_DURATION_MIN)
    )

    completed = df[completed_ok].copy()
    completed["demand_source"] = "completed"
    completed["is_completed"] = 1
    completed["is_cancel_included"] = 0
    completed["scenario_start_time"] = completed["배차일시"]
    completed["scenario_end_time"] = completed["하차일시"]
    completed["scenario_hour"] = completed["scenario_start_time"].dt.hour
    completed["service_duration_source"] = "observed_dispatch_to_dropoff"

    # ------------------------------------------------------------
    # 5. 취소건 포함
    # 바로콜: 즉시취소 제외, 배차 있거나 30분 이상 기다린 취소 포함
    # 전일접수: 예약시각 근처 취소 또는 예약시각 근처 배차만 포함
    #           예약시각보다 거의 하루 빠른 배차취소는 제외
    # ------------------------------------------------------------
    cancel_candidate = df["취소일시"].notna() & ~completed_ok
    cancel = df[cancel_candidate].copy()

    cancel["cancel_delay_from_request_min"] = (
        cancel["취소일시"] - cancel["접수일시"]
    ).dt.total_seconds() / 60.0

    cancel["cancel_before_requested_min"] = (
        cancel["requested_time"] - cancel["취소일시"]
    ).dt.total_seconds() / 60.0

    cancel["dispatch_before_requested_min"] = (
        cancel["requested_time"] - cancel["배차일시"]
    ).dt.total_seconds() / 60.0

    immediate_keep = (
        cancel["call_type"].eq("immediate")
        & (
            cancel["cancel_delay_from_request_min"].isna()
            | cancel["cancel_delay_from_request_min"].ge(IMMEDIATE_CANCEL_MIN)
        )
        & (
            cancel["배차일시"].notna()
            | cancel["cancel_delay_from_request_min"].ge(IMMEDIATE_LONG_WAIT_CANCEL_MIN)
        )
    )

    # 핵심 수정:
    # 전일접수 취소는 배차가 있다는 이유만으로 살리지 않는다.
    # 취소 또는 배차가 예약시각 60분 이내/이후일 때만 수요로 포함한다.
    advance_cancel_near_requested = (
        cancel["cancel_before_requested_min"].notna()
        & cancel["cancel_before_requested_min"].le(ADVANCE_NEAR_CANCEL_MIN)
    )
    advance_dispatch_near_requested = (
        cancel["배차일시"].notna()
        & cancel["dispatch_before_requested_min"].notna()
        & cancel["dispatch_before_requested_min"].le(ADVANCE_NEAR_CANCEL_MIN)
    )
    advance_keep = (
        cancel["call_type"].eq("advance")
        & (advance_cancel_near_requested | advance_dispatch_near_requested)
    )

    cancel = cancel[immediate_keep | advance_keep].copy()

    # 취소건의 scenario_start_time.
    # 전일접수에서 배차가 예약보다 너무 빠른 경우는 dispatch_time을 시작시각으로 쓰지 않는다.
    cancel["dispatch_near_requested"] = (
        cancel["배차일시"].notna()
        & cancel["dispatch_before_requested_min"].notna()
        & cancel["dispatch_before_requested_min"].le(ADVANCE_NEAR_CANCEL_MIN)
    )

    cancel["scenario_start_time"] = pd.NaT

    # 바로콜 취소: 배차가 있으면 배차시각, 없으면 접수시각.
    immediate_cancel = cancel["call_type"].eq("immediate")
    cancel.loc[immediate_cancel & cancel["배차일시"].notna(), "scenario_start_time"] = (
        cancel.loc[immediate_cancel & cancel["배차일시"].notna(), "배차일시"]
    )
    cancel.loc[immediate_cancel & cancel["배차일시"].isna(), "scenario_start_time"] = (
        cancel.loc[immediate_cancel & cancel["배차일시"].isna(), "접수일시"]
    )

    # 전일접수 취소: 예약시각 근처 배차면 배차시각, 아니면 예약시각.
    advance_cancel = cancel["call_type"].eq("advance")
    cancel.loc[advance_cancel & cancel["dispatch_near_requested"], "scenario_start_time"] = (
        cancel.loc[advance_cancel & cancel["dispatch_near_requested"], "배차일시"]
    )
    cancel.loc[advance_cancel & ~cancel["dispatch_near_requested"], "scenario_start_time"] = (
        cancel.loc[advance_cancel & ~cancel["dispatch_near_requested"], "requested_time"]
    )

    cancel["scenario_hour"] = cancel["scenario_start_time"].dt.hour

    cancel = fill_cancel_duration(cancel, completed)
    cancel["scenario_end_time"] = cancel["scenario_start_time"] + pd.to_timedelta(
        cancel["service_duration_min"],
        unit="m",
    )
    cancel["demand_source"] = "cancel_included"
    cancel["is_completed"] = 0
    cancel["is_cancel_included"] = 1

    # ------------------------------------------------------------
    # 6. 최종 수요 데이터
    # ------------------------------------------------------------
    demands = pd.concat([completed, cancel], ignore_index=True)
    demands = demands.sort_values(["scenario_start_time", "original_row_number"]).reset_index(drop=True)

    # 핵심 수정:
    # 2024년 전체 하루만 남긴다. 2025-01-01 같은 partial boundary day 제거.
    boundary_mask = (
        (demands["scenario_start_time"] < YEAR_START)
        | (demands["scenario_start_time"] >= YEAR_END)
    )
    boundary_excluded = demands[boundary_mask].copy()
    demands = demands[~boundary_mask].copy().reset_index(drop=True)

    demands["demand_id"] = [f"D{i:09d}" for i in range(1, len(demands) + 1)]
    demands["scenario_date"] = demands["scenario_start_time"].dt.date.astype("string")
    demands["scenario_hour"] = demands["scenario_start_time"].dt.hour
    demands["scenario_weekday"] = demands["scenario_start_time"].dt.dayofweek
    demands["requested_date"] = demands["requested_time"].dt.date.astype("string")
    demands["requested_hour"] = demands["requested_time"].dt.hour

    demands["advance_slot_date"] = pd.NA
    demands.loc[demands["call_type"].eq("advance"), "advance_slot_date"] = (
        demands.loc[demands["call_type"].eq("advance"), "예정일시"].dt.date.astype("string")
    )

    demands["advance_slot_hour"] = np.nan
    demands.loc[demands["call_type"].eq("advance"), "advance_slot_hour"] = (
        demands.loc[demands["call_type"].eq("advance"), "예정일시"].dt.hour
    )

    demands["vehicle_start_gu"] = demands["출발구"]
    demands["vehicle_end_gu"] = demands["목적구"]
    demands["same_gu_vehicle_required"] = 1

    # ------------------------------------------------------------
    # 7. Rename and final columns
    # ------------------------------------------------------------
    rename = {
        "접수일시": "request_time",
        "예정일시": "scheduled_time",
        "배차일시": "dispatch_time",
        "승차일시": "pickup_time",
        "하차일시": "dropoff_time",
        "취소일시": "cancel_time",
        "출발구": "origin_gu",
        "출발동": "origin_dong",
        "목적구": "dest_gu",
        "목적동": "dest_dong",
        "이용목적": "purpose",
        "승차거리": "distance",
        "차량구분": "vehicle_type",
    }

    demands = demands.rename(columns=rename)
    boundary_excluded = boundary_excluded.rename(columns=rename)
    excluded_non_seoul = excluded_non_seoul.rename(columns=rename)
    reservation_policy_issues = reservation_policy_issues.rename(columns=rename)

    final_cols = [
        "demand_id",
        "source_file",
        "original_row_number",
        "demand_source",
        "call_type",
        "call_type_rule",
        "schedule_status",
        "reservation_invalid_reason",
        "is_completed",
        "is_cancel_included",
        "advance_pulled_forward",
        "request_time",
        "scheduled_time",
        "requested_time",
        "dispatch_time",
        "pickup_time",
        "dropoff_time",
        "cancel_time",
        "scenario_start_time",
        "scenario_end_time",
        "scenario_date",
        "scenario_hour",
        "scenario_weekday",
        "requested_date",
        "requested_hour",
        "advance_slot_date",
        "advance_slot_hour",
        "vehicle_type",
        "purpose",
        "origin_gu",
        "origin_dong",
        "dest_gu",
        "dest_dong",
        "vehicle_start_gu",
        "vehicle_end_gu",
        "same_gu_vehicle_required",
        "distance",
        "service_duration_min",
        "service_duration_source",
        "cancel_delay_from_request_min",
        "cancel_before_requested_min",
        "dispatch_before_requested_min",
        "dispatch_near_requested",
    ]

    for c in final_cols:
        if c not in demands.columns:
            demands[c] = np.nan
    demands = demands[final_cols]

    completed_out = demands[demands["demand_source"].eq("completed")].copy()
    cancel_out = demands[demands["demand_source"].eq("cancel_included")].copy()

    # ------------------------------------------------------------
    # 8. Validation tables
    # ------------------------------------------------------------
    by_call_type = (
        demands.groupby(["call_type", "demand_source"], dropna=False)
        .size()
        .reset_index(name="count")
    )
    by_schedule_status = (
        demands.groupby(["schedule_status", "call_type"], dropna=False)
        .size()
        .reset_index(name="count")
    )
    by_date = (
        demands.groupby(["scenario_date", "call_type"], dropna=False)
        .size()
        .reset_index(name="count")
    )
    by_hour = (
        demands.groupby(["scenario_hour", "call_type"], dropna=False)
        .size()
        .reset_index(name="count")
    )
    by_origin_hour = (
        demands.groupby(["origin_gu", "scenario_hour", "call_type"], dropna=False)
        .size()
        .reset_index(name="count")
    )
    by_od = (
        demands.groupby(["origin_gu", "dest_gu", "call_type"], dropna=False)
        .size()
        .reset_index(name="count")
    )
    duration_sources = (
        demands["service_duration_source"]
        .value_counts(dropna=False)
        .reset_index()
    )
    duration_sources.columns = ["service_duration_source", "count"]

    # 전일접수 100건 cap 검증:
    # 1) 서울 내부 특장차 중 전일접수로 인정된 전체 행 기준
    advance_slot_counts_all = make_advance_slot_counts(df)
    # 2) 최종 수요 데이터 기준
    final_adv_for_count = demands[demands["call_type"].eq("advance")].copy()
    if len(final_adv_for_count):
        advance_slot_counts_final = (
            final_adv_for_count.groupby(["advance_slot_date", "advance_slot_hour"], dropna=False)
            .size()
            .reset_index(name="accepted_reservation_count")
            .sort_values(["advance_slot_date", "advance_slot_hour"])
        )
        advance_slot_counts_final["over_100"] = advance_slot_counts_final["accepted_reservation_count"] > 100
    else:
        advance_slot_counts_final = pd.DataFrame(
            columns=["advance_slot_date", "advance_slot_hour", "accepted_reservation_count", "over_100"]
        )

    schedule_issue_sample = pd.concat(
        [
            reservation_policy_issues.head(3000),
            demands[demands["advance_pulled_forward"].eq(1)].head(3000),
        ],
        ignore_index=True,
    )

    # ------------------------------------------------------------
    # 9. Write outputs
    # ------------------------------------------------------------
    demands.to_csv(OUT_DIR / "special_vehicle_demands.csv", index=False, encoding="utf-8-sig")
    completed_out.to_csv(OUT_DIR / "special_vehicle_completed_clean.csv", index=False, encoding="utf-8-sig")
    cancel_out.to_csv(OUT_DIR / "special_vehicle_cancel_included.csv", index=False, encoding="utf-8-sig")

    boundary_excluded.to_csv(OUT_DIR / "validation_boundary_date_excluded.csv", index=False, encoding="utf-8-sig")
    excluded_non_seoul.head(5000).to_csv(OUT_DIR / "validation_excluded_non_seoul_sample.csv", index=False, encoding="utf-8-sig")
    reservation_policy_issues.to_csv(OUT_DIR / "validation_reservation_policy_issue_rows.csv", index=False, encoding="utf-8-sig")
    schedule_issue_sample.to_csv(OUT_DIR / "validation_schedule_issue_sample.csv", index=False, encoding="utf-8-sig")

    by_call_type.to_csv(OUT_DIR / "validation_by_call_type.csv", index=False, encoding="utf-8-sig")
    by_schedule_status.to_csv(OUT_DIR / "validation_by_schedule_status.csv", index=False, encoding="utf-8-sig")
    by_date.to_csv(OUT_DIR / "validation_by_date.csv", index=False, encoding="utf-8-sig")
    by_hour.to_csv(OUT_DIR / "validation_by_hour.csv", index=False, encoding="utf-8-sig")
    by_origin_hour.to_csv(OUT_DIR / "validation_by_origin_hour.csv", index=False, encoding="utf-8-sig")
    by_od.to_csv(OUT_DIR / "validation_by_od.csv", index=False, encoding="utf-8-sig")
    duration_sources.to_csv(OUT_DIR / "validation_duration_source_counts.csv", index=False, encoding="utf-8-sig")

    advance_slot_counts_all.to_csv(OUT_DIR / "validation_advance_slot_counts.csv", index=False, encoding="utf-8-sig")
    advance_slot_counts_final.to_csv(OUT_DIR / "validation_advance_slot_counts_final_demands.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------
    # 10. Summary
    # ------------------------------------------------------------
    over_100_all = int(advance_slot_counts_all["over_100"].sum()) if len(advance_slot_counts_all) else 0
    over_100_final = int(advance_slot_counts_final["over_100"].sum()) if len(advance_slot_counts_final) else 0

    missing_start = int(demands["scenario_start_time"].isna().sum())
    missing_duration = int(demands["service_duration_min"].isna().sum())
    missing_od = int(demands["origin_gu"].isna().sum() + demands["dest_gu"].isna().sum())
    unique_days = int(demands["scenario_date"].nunique(dropna=True))

    status = "PASS"
    if len(demands) == 0:
        status = "FAIL"
    if over_100_all > 0 or over_100_final > 0:
        status = "WARN"
    if missing_start > 0 or missing_duration > 0 or missing_od > 0:
        status = "FAIL"
    if unique_days != 366:
        status = "WARN"

    daily_counts = demands.groupby("scenario_date").size()

    summary = {
        "status": status,
        "row_counts": {
            "raw_total": raw_total,
            "special_vehicle_rows": special_rows,
            "seoul_internal_special_rows": seoul_internal_rows,
            "excluded_non_seoul_or_regional_rows": int(len(excluded_non_seoul)),
            "reservation_policy_issue_rows_flagged": int(len(reservation_policy_issues)),
            "completed_valid_rows_final": int(len(completed_out)),
            "cancel_included_rows_final": int(len(cancel_out)),
            "boundary_date_excluded_rows": int(len(boundary_excluded)),
            "processed_demand_rows": int(len(demands)),
        },
        "business_rules": {
            "advance_definition": "예약* + scheduled next day 07/08/10:00~10 + request within 24h window",
            "advance_capacity_check": "accepted advance reservations per scheduled date-hour should be <= 100",
            "pulled_forward_policy": "kept as advance; flagged when dispatch/pickup >=10 minutes before scheduled_time",
            "advance_cancel_policy": "include only if cancel or dispatch occurred within 60 minutes before requested_time or after requested_time",
            "service_duration_definition": "dropoff_time - dispatch_time",
            "scenario_year_filter": "scenario_start_time in [2024-01-01, 2025-01-01)",
            "seoul_internal_only": True,
            "same_gu_vehicle_required": True,
        },
        "advance_slot_capacity_all_accepted": {
            "slot_count_rows": int(len(advance_slot_counts_all)),
            "max_accepted_reservation_count": int(advance_slot_counts_all["accepted_reservation_count"].max()) if len(advance_slot_counts_all) else 0,
            "over_100_slot_count": over_100_all,
        },
        "advance_slot_capacity_final_demands": {
            "slot_count_rows": int(len(advance_slot_counts_final)),
            "max_accepted_reservation_count": int(advance_slot_counts_final["accepted_reservation_count"].max()) if len(advance_slot_counts_final) else 0,
            "over_100_slot_count": over_100_final,
        },
        "processed_data_quality": {
            "unique_scenario_days": unique_days,
            "missing_scenario_start_time": missing_start,
            "missing_duration": missing_duration,
            "missing_od": missing_od,
            "duration_imputation_share": float((demands["service_duration_source"] != "observed_dispatch_to_dropoff").mean()) if len(demands) else None,
        },
        "call_type_counts": by_call_type.to_dict(orient="records"),
        "schedule_status_counts": by_schedule_status.to_dict(orient="records"),
        "duration_dispatch_to_dropoff_min": pct_summary(demands["service_duration_min"]),
        "daily_demand_count": pct_summary(daily_counts),
    }

    with (OUT_DIR / "validation_summary.json").open("w", encoding="utf-8") as f:
        json.dump(json_safe(summary), f, ensure_ascii=False, indent=2)

    write_report(summary)

    log(f"completed_valid_rows_final={len(completed_out):,}")
    log(f"cancel_included_rows_final={len(cancel_out):,}")
    log(f"boundary_date_excluded_rows={len(boundary_excluded):,}")
    log(f"processed_demand_rows={len(demands):,}")
    log(f"advance_slot_over_100_count_all_accepted={over_100_all:,}")
    log(f"advance_slot_over_100_count_final_demands={over_100_final:,}")
    log(f"unique_scenario_days={unique_days:,}")
    log(f"scenario_usability_status={status}")
    log("Done")


if __name__ == "__main__":
    main()
