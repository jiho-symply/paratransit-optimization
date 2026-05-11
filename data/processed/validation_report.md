# Preprocessing validation report

## Status: `PASS`

## Row counts

- raw_total: `1,695,539`
- special_vehicle_rows: `1,528,386`
- seoul_internal_special_rows: `1,410,735`
- excluded_non_seoul_or_regional_rows: `117,651`
- reservation_policy_issue_rows_flagged: `140`
- completed_valid_rows_final: `1,145,851`
- cancel_included_rows_final: `116,531`
- boundary_date_excluded_rows: `4`
- processed_demand_rows: `1,262,382`

## Advance slot capacity: all accepted advance calls

- slot_count_rows: `1098`
- max_accepted_reservation_count: `90`
- over_100_slot_count: `0`

## Advance slot capacity: final demand data

- slot_count_rows: `1098`
- max_accepted_reservation_count: `84`
- over_100_slot_count: `0`

## Processed data quality

- unique_scenario_days: `366`
- missing_scenario_start_time: `0`
- missing_duration: `0`
- missing_od: `0`
- duration_imputation_share: `0.09231041000267748`

## Output files

- `special_vehicle_demands.csv`
- `special_vehicle_completed_clean.csv`
- `special_vehicle_cancel_included.csv`
- `validation_summary.json`
- `validation_advance_slot_counts.csv`
- `validation_advance_slot_counts_final_demands.csv`
- `validation_boundary_date_excluded.csv`
- `validation_reservation_policy_issue_rows.csv`
- `validation_schedule_issue_sample.csv`