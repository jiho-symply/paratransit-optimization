from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
IN_FILE = ROOT / "data" / "processed" / "special_vehicle_demands.csv"
OUTPUT_ROOT = ROOT / "outputs"
OUT_DIR = OUTPUT_ROOT / "strata_analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)

YEAR_START = pd.Timestamp("2024-01-01")
YEAR_END = pd.Timestamp("2025-01-01")

# 2024 Korean public holidays used for the current experiment.
# Add future-year dates here when 2025+ data are added.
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

GU_ORDER = [
    "강남구", "강동구", "강북구", "강서구", "관악구",
    "광진구", "구로구", "금천구", "노원구", "도봉구",
    "동대문구", "동작구", "마포구", "서대문구", "서초구",
    "성동구", "성북구", "송파구", "양천구", "영등포구",
    "용산구", "은평구", "종로구", "중구", "중랑구",
]

CALL_TYPES = ["advance", "immediate"]
# Main strata now explicitly include holiday-aware service_day_type.
STRATA_COLS = ["service_day_type", "season", "school_period"]


def season_from_month(month: int) -> str:
    if month in (3, 4, 5):
        return "spring"
    if month in (6, 7, 8):
        return "summer"
    if month in (9, 10, 11):
        return "fall"
    return "winter"


def is_vacation(ts: pd.Timestamp) -> bool:
    for start, end in VACATION_RANGES:
        if start <= ts <= end:
            return True
    return False


def add_date_strata(frame: pd.DataFrame, date_col: str) -> pd.DataFrame:
    out = frame.copy()
    d = pd.to_datetime(out[date_col]).dt.normalize()
    out[date_col] = d
    out["weekday"] = d.dt.dayofweek
    out["weekday_name"] = d.dt.day_name()
    out["is_public_holiday"] = d.dt.strftime("%Y-%m-%d").isin(PUBLIC_HOLIDAYS).astype(int)
    out["day_type"] = np.where(out["weekday"] >= 5, "weekend", "weekday")

    # holiday-aware strata for future sampling/modeling.
    out["service_day_type"] = "regular_weekday"
    out.loc[(out["weekday"] >= 5) & out["is_public_holiday"].eq(0), "service_day_type"] = "weekend_nonholiday"
    out.loc[out["is_public_holiday"].eq(1), "service_day_type"] = "public_holiday"
    out["workday_type"] = np.where(
        out["service_day_type"].eq("regular_weekday"),
        "regular_weekday",
        "holiday_or_weekend",
    )

    out["month"] = d.dt.month
    out["season"] = out["month"].map(season_from_month)
    out["school_period"] = ["vacation" if is_vacation(x) else "semester" for x in d]
    out["stratum"] = out["service_day_type"] + "|" + out["season"] + "|" + out["school_period"]
    return out


def q05(x: pd.Series) -> float:
    return float(x.quantile(0.05))


def q25(x: pd.Series) -> float:
    return float(x.quantile(0.25))


def q50(x: pd.Series) -> float:
    return float(x.quantile(0.50))


def q75(x: pd.Series) -> float:
    return float(x.quantile(0.75))


def q95(x: pd.Series) -> float:
    return float(x.quantile(0.95))


def q99(x: pd.Series) -> float:
    return float(x.quantile(0.99))


def safe_ratio(a: float, b: float) -> float | None:
    if b == 0 or pd.isna(b):
        return None
    return float(a / b)


def summary_stats(grouped: pd.core.groupby.generic.SeriesGroupBy) -> pd.DataFrame:
    return grouped.agg(
        count="count",
        mean="mean",
        std="std",
        min="min",
        p05=q05,
        p25=q25,
        median="median",
        p75=q75,
        p95=q95,
        p99=q99,
        max="max",
    ).reset_index()


def make_plot_daily_box(daily: pd.DataFrame) -> None:
    for col, title, filename in [
        ("day_type", "Daily demand by weekday/weekend", "plot_daily_demand_by_day_type.png"),
        ("service_day_type", "Daily demand by holiday-aware service day type", "plot_daily_demand_by_service_day_type.png"),
        ("season", "Daily demand by season", "plot_daily_demand_by_season.png"),
        ("school_period", "Daily demand by school period", "plot_daily_demand_by_school_period.png"),
    ]:
        plt.figure(figsize=(8, 5))
        daily.boxplot(column="total", by=col, grid=False, rot=20)
        plt.title(title)
        plt.suptitle("")
        plt.xlabel(col)
        plt.ylabel("daily demand count")
        plt.tight_layout()
        plt.savefig(OUT_DIR / filename, dpi=150)
        plt.close()


def make_plot_hour_profiles(hour_profile: pd.DataFrame) -> None:
    for call_type in CALL_TYPES:
        tmp = hour_profile[hour_profile["call_type"].eq(call_type)]
        if tmp.empty:
            continue

        for col, filename_suffix in [
            ("day_type", "day_type"),
            ("service_day_type", "service_day_type"),
            ("season", "season"),
            ("school_period", "school_period"),
        ]:
            plt.figure(figsize=(9, 5))
            pivot = tmp.pivot_table(
                index="scenario_hour",
                columns=col,
                values="avg_count_per_day",
                aggfunc="mean",
            ).sort_index()
            pivot.plot(ax=plt.gca())
            plt.title(f"Average hourly {call_type} demand by {col}")
            plt.xlabel("hour")
            plt.ylabel("average count per day")
            plt.tight_layout()
            plt.savefig(OUT_DIR / f"plot_hour_profile_{call_type}_by_{filename_suffix}.png", dpi=150)
            plt.close()


def main() -> None:
    print(f"Reading {IN_FILE}")
    df = pd.read_csv(IN_FILE, encoding="utf-8-sig", low_memory=False)
    print(f"processed rows={len(df):,}")

    df["scenario_start_time"] = pd.to_datetime(df["scenario_start_time"], errors="coerce")
    df["scenario_end_time"] = pd.to_datetime(df["scenario_end_time"], errors="coerce")
    df["service_duration_min"] = pd.to_numeric(df["service_duration_min"], errors="coerce")
    df["is_cancel_included"] = pd.to_numeric(df["is_cancel_included"], errors="coerce").fillna(0).astype(int)

    before = len(df)
    df = df[(df["scenario_start_time"] >= YEAR_START) & (df["scenario_start_time"] < YEAR_END)].copy()
    print(f"rows in 2024 horizon={len(df):,}; boundary rows removed={before - len(df):,}")

    df["scenario_date"] = df["scenario_start_time"].dt.normalize()
    df["scenario_hour"] = df["scenario_start_time"].dt.hour
    df = add_date_strata(df, "scenario_date")

    date_frame = pd.DataFrame({"scenario_date": pd.date_range(YEAR_START, YEAR_END - pd.Timedelta(days=1), freq="D")})
    date_frame = add_date_strata(date_frame, "scenario_date")

    # Daily pool with zero-filled dates.
    daily_call_counts = (
        df.groupby(["scenario_date", "call_type"], dropna=False)
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    for c in CALL_TYPES:
        if c not in daily_call_counts.columns:
            daily_call_counts[c] = 0

    daily_cancel = df.groupby("scenario_date", dropna=False)["is_cancel_included"].sum().rename("cancel_included").reset_index()
    daily_duration = (
        df.groupby("scenario_date", dropna=False)["service_duration_min"]
        .agg(mean_occupancy_min="mean", median_occupancy_min="median", p95_occupancy_min=q95)
        .reset_index()
    )

    daily = date_frame.merge(daily_call_counts, on="scenario_date", how="left")
    daily = daily.merge(daily_cancel, on="scenario_date", how="left")
    daily = daily.merge(daily_duration, on="scenario_date", how="left")
    daily[CALL_TYPES + ["cancel_included"]] = daily[CALL_TYPES + ["cancel_included"]].fillna(0).astype(int)
    daily["total"] = daily[CALL_TYPES].sum(axis=1)
    daily["cancel_share"] = np.where(daily["total"] > 0, daily["cancel_included"] / daily["total"], 0.0)
    daily["scenario_date"] = daily["scenario_date"].dt.strftime("%Y-%m-%d")
    daily.to_csv(OUT_DIR / "strata_sampling_pool.csv", index=False, encoding="utf-8-sig")

    # Daily summaries.
    daily_summary_cols = ["day_type", "service_day_type", "workday_type", "season", "school_period"]
    for cols, filename in [
        (["day_type"], "strata_daily_summary_by_day_type.csv"),
        (["service_day_type"], "strata_daily_summary_by_service_day_type.csv"),
        (["workday_type"], "strata_daily_summary_by_workday_type.csv"),
        (["season"], "strata_daily_summary_by_season.csv"),
        (["school_period"], "strata_daily_summary_by_school_period.csv"),
        (STRATA_COLS, "strata_daily_summary.csv"),
    ]:
        s = (
            daily.groupby(cols, dropna=False)
            .agg(
                n_days=("scenario_date", "count"),
                total_sum=("total", "sum"),
                total_mean=("total", "mean"),
                total_std=("total", "std"),
                total_min=("total", "min"),
                total_p05=("total", q05),
                total_p25=("total", q25),
                total_median=("total", q50),
                total_p75=("total", q75),
                total_p95=("total", q95),
                total_max=("total", "max"),
                advance_mean=("advance", "mean"),
                immediate_mean=("immediate", "mean"),
                cancel_share_mean=("cancel_share", "mean"),
                mean_occupancy_min=("mean_occupancy_min", "mean"),
                median_occupancy_min=("median_occupancy_min", "mean"),
                p95_occupancy_min=("p95_occupancy_min", "mean"),
            )
            .reset_index()
        )
        s.to_csv(OUT_DIR / filename, index=False, encoding="utf-8-sig")

    # Vehicle occupancy summaries.
    vehicle_occupancy_summary = summary_stats(df.groupby(STRATA_COLS + ["call_type"], dropna=False)["service_duration_min"])
    vehicle_occupancy_summary.to_csv(OUT_DIR / "vehicle_occupancy_summary.csv", index=False, encoding="utf-8-sig")

    vehicle_occupancy_by_service_day = summary_stats(df.groupby(["service_day_type", "call_type"], dropna=False)["service_duration_min"])
    vehicle_occupancy_by_service_day.to_csv(OUT_DIR / "vehicle_occupancy_by_service_day_type.csv", index=False, encoding="utf-8-sig")

    # Hourly profile with zero-filled rows.
    hours = pd.DataFrame({"scenario_hour": list(range(24))})
    call_type_frame = pd.DataFrame({"call_type": CALL_TYPES})
    date_hour = date_frame.merge(hours, how="cross").merge(call_type_frame, how="cross")

    hour_counts = (
        df.groupby(["scenario_date", "scenario_hour", "call_type"], dropna=False)
        .size()
        .rename("count")
        .reset_index()
    )
    hour_counts["scenario_date"] = pd.to_datetime(hour_counts["scenario_date"]).dt.normalize()
    date_hour = date_hour.merge(hour_counts, on=["scenario_date", "scenario_hour", "call_type"], how="left")
    date_hour["count"] = date_hour["count"].fillna(0).astype(int)

    hour_profile_group_cols = ["day_type", "service_day_type", "workday_type", "season", "school_period", "scenario_hour", "call_type"]
    hour_profile = (
        date_hour.groupby(hour_profile_group_cols, dropna=False)["count"]
        .agg(avg_count_per_day="mean", p50_count=q50, p95_count=q95, max_count="max")
        .reset_index()
        .sort_values(hour_profile_group_cols)
    )
    hour_profile.to_csv(OUT_DIR / "strata_hour_profile.csv", index=False, encoding="utf-8-sig")

    # Origin profiles.
    gu_frame = pd.DataFrame({"origin_gu": GU_ORDER})
    date_origin = date_frame.merge(gu_frame, how="cross").merge(call_type_frame, how="cross")
    origin_counts = (
        df.groupby(["scenario_date", "origin_gu", "call_type"], dropna=False)
        .size()
        .rename("count")
        .reset_index()
    )
    origin_counts["scenario_date"] = pd.to_datetime(origin_counts["scenario_date"]).dt.normalize()
    date_origin = date_origin.merge(origin_counts, on=["scenario_date", "origin_gu", "call_type"], how="left")
    date_origin["count"] = date_origin["count"].fillna(0).astype(int)

    origin_profile = (
        date_origin.groupby(STRATA_COLS + ["origin_gu", "call_type"], dropna=False)["count"]
        .agg(avg_count_per_day="mean", p50_count=q50, p95_count=q95, max_count="max")
        .reset_index()
        .sort_values(STRATA_COLS + ["call_type", "avg_count_per_day"], ascending=[True, True, True, True, False])
    )
    origin_profile.to_csv(OUT_DIR / "strata_origin_profile.csv", index=False, encoding="utf-8-sig")

    # OD top 50.
    n_days_by_stratum = daily.groupby(STRATA_COLS, dropna=False).size().rename("n_days").reset_index()
    od_counts = (
        df.groupby(STRATA_COLS + ["origin_gu", "dest_gu", "call_type"], dropna=False)
        .size()
        .rename("count")
        .reset_index()
        .merge(n_days_by_stratum, on=STRATA_COLS, how="left")
    )
    od_counts["avg_count_per_day"] = od_counts["count"] / od_counts["n_days"]
    od_counts = od_counts.sort_values(STRATA_COLS + ["count"], ascending=[True, True, True, False])
    od_counts.groupby(STRATA_COLS, group_keys=False).head(50).to_csv(OUT_DIR / "strata_od_top50.csv", index=False, encoding="utf-8-sig")

    # Diagnostics.
    day_type_means = daily.groupby("day_type")["total"].mean().to_dict()
    service_day_means = daily.groupby("service_day_type")["total"].mean().to_dict()
    workday_means = daily.groupby("workday_type")["total"].mean().to_dict()
    season_means = daily.groupby("season")["total"].mean().to_dict()
    school_means = daily.groupby("school_period")["total"].mean().to_dict()

    diagnostics = {
        "n_rows_used": int(len(df)),
        "n_days_used": int(daily["scenario_date"].nunique()),
        "public_holiday_dates_used": sorted(daily.loc[daily["is_public_holiday"].eq(1), "scenario_date"].tolist()),
        "public_holiday_day_count": int(daily["is_public_holiday"].sum()),
        "total_daily_mean": float(daily["total"].mean()),
        "total_daily_p05": float(daily["total"].quantile(0.05)),
        "total_daily_p95": float(daily["total"].quantile(0.95)),
        "mean_vehicle_occupancy_min": float(df["service_duration_min"].mean()),
        "median_vehicle_occupancy_min": float(df["service_duration_min"].median()),
        "p95_vehicle_occupancy_min": float(df["service_duration_min"].quantile(0.95)),
        "day_type_mean_daily_total": {k: float(v) for k, v in day_type_means.items()},
        "service_day_type_mean_daily_total": {k: float(v) for k, v in service_day_means.items()},
        "workday_type_mean_daily_total": {k: float(v) for k, v in workday_means.items()},
        "season_mean_daily_total": {k: float(v) for k, v in season_means.items()},
        "school_period_mean_daily_total": {k: float(v) for k, v in school_means.items()},
        "weekday_to_weekend_mean_ratio": safe_ratio(day_type_means.get("weekday", np.nan), day_type_means.get("weekend", np.nan)),
        "regular_weekday_to_holiday_or_weekend_mean_ratio": safe_ratio(workday_means.get("regular_weekday", np.nan), workday_means.get("holiday_or_weekend", np.nan)),
        "regular_weekday_to_public_holiday_mean_ratio": safe_ratio(service_day_means.get("regular_weekday", np.nan), service_day_means.get("public_holiday", np.nan)),
        "regular_weekday_to_weekend_nonholiday_mean_ratio": safe_ratio(service_day_means.get("regular_weekday", np.nan), service_day_means.get("weekend_nonholiday", np.nan)),
        "max_season_to_min_season_mean_ratio": safe_ratio(max(season_means.values()), min(season_means.values())) if season_means else None,
        "semester_to_vacation_mean_ratio": safe_ratio(school_means.get("semester", np.nan), school_means.get("vacation", np.nan)),
        "recommendation": [],
    }

    if diagnostics["regular_weekday_to_holiday_or_weekend_mean_ratio"] is not None and abs(diagnostics["regular_weekday_to_holiday_or_weekend_mean_ratio"] - 1.0) >= 0.15:
        diagnostics["recommendation"].append("holiday-aware regular_weekday vs holiday_or_weekend stratification is useful")
    if diagnostics["regular_weekday_to_public_holiday_mean_ratio"] is not None and abs(diagnostics["regular_weekday_to_public_holiday_mean_ratio"] - 1.0) >= 0.15:
        diagnostics["recommendation"].append("public_holiday should be tracked separately when enough holiday scenarios are available")
    if diagnostics["weekday_to_weekend_mean_ratio"] is not None and abs(diagnostics["weekday_to_weekend_mean_ratio"] - 1.0) >= 0.15:
        diagnostics["recommendation"].append("weekday/weekend stratification is useful")
    if diagnostics["max_season_to_min_season_mean_ratio"] is not None and diagnostics["max_season_to_min_season_mean_ratio"] >= 1.15:
        diagnostics["recommendation"].append("season stratification is useful")
    if diagnostics["semester_to_vacation_mean_ratio"] is not None and abs(diagnostics["semester_to_vacation_mean_ratio"] - 1.0) >= 0.10:
        diagnostics["recommendation"].append("school semester/vacation stratification may be useful")
    if not diagnostics["recommendation"]:
        diagnostics["recommendation"].append("no strong stratification effect found by simple mean-ratio checks")

    with (OUT_DIR / "strata_diagnostics.json").open("w", encoding="utf-8") as f:
        json.dump(diagnostics, f, ensure_ascii=False, indent=2)

    make_plot_daily_box(daily)
    make_plot_hour_profiles(hour_profile)

    report = []
    report.append("# Demand stratum analysis")
    report.append("")
    report.append("## Data")
    report.append(f"- Rows used: `{diagnostics['n_rows_used']:,}`")
    report.append(f"- Days used: `{diagnostics['n_days_used']:,}`")
    report.append(f"- Public holiday days: `{diagnostics['public_holiday_day_count']}`")
    report.append(f"- Daily total mean: `{diagnostics['total_daily_mean']:.2f}`")
    report.append(f"- Daily total p05: `{diagnostics['total_daily_p05']:.2f}`")
    report.append(f"- Daily total p95: `{diagnostics['total_daily_p95']:.2f}`")
    report.append("")
    report.append("## Vehicle occupancy time")
    report.append(f"- Mean occupancy: `{diagnostics['mean_vehicle_occupancy_min']:.2f}` minutes")
    report.append(f"- Median occupancy: `{diagnostics['median_vehicle_occupancy_min']:.2f}` minutes")
    report.append(f"- P95 occupancy: `{diagnostics['p95_vehicle_occupancy_min']:.2f}` minutes")
    report.append("")
    report.append("## Mean daily demand by service day type")
    for k, v in diagnostics["service_day_type_mean_daily_total"].items():
        report.append(f"- {k}: `{v:.2f}`")
    report.append("")
    report.append("## Mean daily demand by workday type")
    for k, v in diagnostics["workday_type_mean_daily_total"].items():
        report.append(f"- {k}: `{v:.2f}`")
    report.append("")
    report.append("## Mean daily demand by season")
    for k, v in diagnostics["season_mean_daily_total"].items():
        report.append(f"- {k}: `{v:.2f}`")
    report.append("")
    report.append("## Mean daily demand by school period")
    for k, v in diagnostics["school_period_mean_daily_total"].items():
        report.append(f"- {k}: `{v:.2f}`")
    report.append("")
    report.append("## Diagnostics")
    for key in [
        "weekday_to_weekend_mean_ratio",
        "regular_weekday_to_holiday_or_weekend_mean_ratio",
        "regular_weekday_to_public_holiday_mean_ratio",
        "regular_weekday_to_weekend_nonholiday_mean_ratio",
        "max_season_to_min_season_mean_ratio",
        "semester_to_vacation_mean_ratio",
    ]:
        report.append(f"- {key}: `{diagnostics[key]}`")
    report.append("")
    report.append("## Recommendation")
    for rec in diagnostics["recommendation"]:
        report.append(f"- {rec}")
    report.append("")
    report.append("## Output files")
    for name in [
        "strata_sampling_pool.csv",
        "strata_daily_summary.csv",
        "strata_daily_summary_by_service_day_type.csv",
        "strata_daily_summary_by_workday_type.csv",
        "vehicle_occupancy_summary.csv",
        "vehicle_occupancy_by_service_day_type.csv",
        "strata_hour_profile.csv",
        "strata_origin_profile.csv",
        "strata_od_top50.csv",
        "strata_diagnostics.json",
    ]:
        report.append(f"- `{name}`")
    (OUT_DIR / "strata_report.md").write_text("\n".join(report), encoding="utf-8")

    print(f"Wrote outputs to {OUT_DIR}")
    print("Done")


if __name__ == "__main__":
    main()
