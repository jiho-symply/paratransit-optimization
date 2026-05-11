# Demand stratum analysis

## Data
- Rows used: `1,262,382`
- Days used: `366`
- Public holiday days: `18`
- Daily total mean: `3449.13`
- Daily total p05: `1551.00`
- Daily total p95: `4484.75`

## Vehicle occupancy time
- Mean occupancy: `43.68` minutes
- Median occupancy: `39.42` minutes
- P95 occupancy: `81.79` minutes

## Mean daily demand by service day type
- public_holiday: `1511.33`
- regular_weekday: `4279.70`
- weekend_nonholiday: `1763.29`

## Mean daily demand by workday type
- holiday_or_weekend: `1725.18`
- regular_weekday: `4279.70`

## Mean daily demand by season
- fall: `3380.73`
- spring: `3479.32`
- summer: `3541.24`
- winter: `3393.90`

## Mean daily demand by school period
- semester: `3461.24`
- vacation: `3422.70`

## Diagnostics
- weekday_to_weekend_mean_ratio: `2.3502722072402613`
- regular_weekday_to_holiday_or_weekend_mean_ratio: `2.4807319586262646`
- regular_weekday_to_public_holiday_mean_ratio: `2.8317382475904056`
- regular_weekday_to_weekend_nonholiday_mean_ratio: `2.4271148669827296`
- max_season_to_min_season_mean_ratio: `1.0474791184334111`
- semester_to_vacation_mean_ratio: `1.0112622855292581`

## Recommendation
- holiday-aware regular_weekday vs holiday_or_weekend stratification is useful
- public_holiday should be tracked separately when enough holiday scenarios are available
- weekday/weekend stratification is useful

## Output files
- `strata_sampling_pool.csv`
- `strata_daily_summary.csv`
- `strata_daily_summary_by_service_day_type.csv`
- `strata_daily_summary_by_workday_type.csv`
- `vehicle_occupancy_summary.csv`
- `vehicle_occupancy_by_service_day_type.csv`
- `strata_hour_profile.csv`
- `strata_origin_profile.csv`
- `strata_od_top50.csv`
- `strata_diagnostics.json`