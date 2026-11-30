-- =====================================================================
-- analysis.sql  -  Part 1: SQL analytics for the Bengaluru cancellation project
--
-- Data is SYNTHETIC. Run each block separately, or the whole file with:
--     psql -d uber_cancellation -f sql/analysis.sql
-- Each block starts with "-- name: <id>" so the test-suite can find it.
--
-- METRIC DEFINITIONS (also in CASE_STUDY.md)
--   request                  one row = one ride request
--   cancellation             ride_status = 'cancelled'  (rider OR driver, any stage incl. searching)
--   no_driver_found (NDF)    search timed out, nobody assigned. NOT counted as a cancellation,
--                            but counted in "failed fulfilment" and in revenue-at-risk.
--   cancellation rate        cancellations / requests
--   failed-fulfilment rate   (cancellations + NDF) / requests
--   matched ride             a driver was assigned (is_matched = 1). The ML model's population,
--                            because ETA drift / deadhead only exist once a driver is assigned.
--   matched cancel rate      cancellations among matched rides
--   platform revenue at risk take_rate x quoted fare of cancelled + NDF rides  (NOT the full fare)
--   take_rate                20% = PROJECT ASSUMPTION (see CASE_STUDY.md section 6)
--   CI                       Wilson 95% interval, functions defined in schema.sql
-- =====================================================================


-- name: q01_funnel
-- How do requests end? (base rates every later number is compared with)
SELECT ride_status,
       COUNT(*)                                          AS requests,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct_of_requests
FROM rides
GROUP BY ride_status
ORDER BY requests DESC;


-- name: q02_zone_cancellation
-- Where do cancellations happen? Zones ranked with 95% CIs.
SELECT pickup_zone,
       COUNT(*)                                                         AS requests,
       SUM(is_cancelled)                                                AS cancellations,
       ROUND(100.0 * SUM(is_cancelled) / COUNT(*), 2)                   AS cancel_rate_pct,
       ROUND(CAST(100 * wilson_lo(SUM(is_cancelled), COUNT(*)) AS numeric), 2) AS ci_low_pct,
       ROUND(CAST(100 * wilson_hi(SUM(is_cancelled), COUNT(*)) AS numeric), 2) AS ci_high_pct,
       ROUND(100.0 * SUM(CASE WHEN ride_status = 'no_driver_found' THEN 1 ELSE 0 END) / COUNT(*), 2) AS ndf_rate_pct,
       ROUND(100.0 * (SUM(is_cancelled) + SUM(CASE WHEN ride_status = 'no_driver_found' THEN 1 ELSE 0 END)) / COUNT(*), 2)
                                                                        AS failed_fulfilment_pct
FROM rides
GROUP BY pickup_zone
ORDER BY cancel_rate_pct DESC;


-- name: q03_hour_profile
-- When? Cancellation rate by hour of request (IST), with demand volume.
SELECT request_hour,
       COUNT(*)                                       AS requests,
       ROUND(100.0 * SUM(is_cancelled) / COUNT(*), 2) AS cancel_rate_pct,
       ROUND(AVG(surge_request), 3)                   AS avg_surge_at_request
FROM rides
GROUP BY request_hour
ORDER BY request_hour;


-- name: q04_vehicle_payment
-- Vehicle type x payment type (matched rides: a driver could have cancelled).
SELECT vehicle_type, payment_type,
       COUNT(*)                                       AS matched_rides,
       ROUND(100.0 * SUM(is_cancelled) / COUNT(*), 2) AS cancel_rate_pct,
       ROUND(100.0 * SUM(CASE WHEN cancelled_by = 'driver' THEN 1 ELSE 0 END) / COUNT(*), 2) AS driver_cancel_pct
FROM rides
WHERE is_matched = 1
GROUP BY vehicle_type, payment_type
HAVING COUNT(*) >= 300
ORDER BY cancel_rate_pct DESC;


-- name: q05_rain_bands
-- Monsoon effect: rain category at request time (project-defined bins, mm/hour).
SELECT rain_category,
       COUNT(*)                                       AS matched_rides,
       ROUND(100.0 * SUM(is_cancelled) / COUNT(*), 2) AS cancel_rate_pct,
       ROUND(CAST(100 * wilson_lo(SUM(is_cancelled), COUNT(*)) AS numeric), 2) AS ci_low_pct,
       ROUND(CAST(100 * wilson_hi(SUM(is_cancelled), COUNT(*)) AS numeric), 2) AS ci_high_pct,
       ROUND(AVG(eta_drift_min), 2)                   AS avg_eta_drift_min,
       ROUND(AVG(surge_shock_pct), 2)                 AS avg_surge_shock_pct
FROM rides
WHERE is_matched = 1
GROUP BY rain_category
ORDER BY CASE rain_category WHEN 'none' THEN 1 WHEN 'light' THEN 2 WHEN 'moderate' THEN 3 ELSE 4 END;


-- name: q06_eta_drift_bins
-- Driver 1 - ETA delay drift (assigned ETA minus quoted ETA, minutes), 1-minute bins
-- (extreme tails are pooled into -2 and 20).
SELECT CASE WHEN eta_drift_min < -2 THEN -2 WHEN eta_drift_min >= 20 THEN 20
            ELSE floor(eta_drift_min) END                AS drift_bin_min,
       COUNT(*)                                          AS matched_rides,
       ROUND(100.0 * SUM(is_cancelled) / COUNT(*), 2)    AS cancel_rate_pct,
       ROUND(CAST(100 * wilson_lo(SUM(is_cancelled), COUNT(*)) AS numeric), 2) AS ci_low_pct,
       ROUND(CAST(100 * wilson_hi(SUM(is_cancelled), COUNT(*)) AS numeric), 2) AS ci_high_pct
FROM rides
WHERE is_matched = 1
GROUP BY 1
ORDER BY 1;


-- name: q07_tipping_point
-- THE "TIPPING POINT". Instead of eyeballing a chart we ask: which single cut-off on ETA drift
-- best separates low-cancellation rides from high-cancellation rides?
-- For every candidate cut-off we compare "one common rate" against "two rates (below / at-or-above)"
-- using the binomial log-likelihood gain (equivalent to a likelihood-ratio test; 2 x gain ~ chi-square
-- with 1 d.f. - the cut-off search makes the p-value optimistic, so treat it as a descriptive
-- change-point, not a hypothesis test). Each side must contain >= 500 rides.
WITH m AS (
    SELECT CASE WHEN eta_drift_min < -2 THEN -2 WHEN eta_drift_min >= 20 THEN 20
                ELSE floor(eta_drift_min) END AS b,
           is_cancelled
    FROM rides WHERE is_matched = 1
),
bins AS (SELECT b, COUNT(*) AS n, SUM(is_cancelled) AS k FROM m GROUP BY b),
cum AS (
    SELECT b, n, k,
           SUM(n) OVER (ORDER BY b) AS n_left, SUM(k) OVER (ORDER BY b) AS k_left,
           SUM(n) OVER ()           AS n_all,  SUM(k) OVER ()           AS k_all
    FROM bins
),
scored AS (
    SELECT b + 1                                    AS tipping_point_min,   -- "drift >= this many minutes"
           n_left, k_left, n_all - n_left AS n_right, k_all - k_left AS k_right,
           binom_ll(k_left, n_left) + binom_ll(k_all - k_left, n_all - n_left) - binom_ll(k_all, n_all) AS ll_gain
    FROM cum
    WHERE n_left >= 500 AND n_all - n_left >= 500
)
SELECT tipping_point_min,
       ROUND(CAST(100.0 * k_left  / n_left  AS numeric), 2) AS cancel_rate_below_pct,
       ROUND(CAST(100.0 * k_right / n_right AS numeric), 2) AS cancel_rate_at_or_above_pct,
       ROUND(CAST((1.0 * k_right / n_right) / (1.0 * k_left / n_left) AS numeric), 2) AS rate_ratio,
       ROUND(CAST(100 * wilson_lo(k_right, n_right) AS numeric), 2) AS above_ci_low_pct,
       ROUND(CAST(100 * wilson_hi(k_right, n_right) AS numeric), 2) AS above_ci_high_pct,
       n_left AS rides_below, n_right AS rides_at_or_above,
       ROUND(CAST(2 * ll_gain AS numeric), 1)                      AS lr_statistic
FROM scored
ORDER BY ll_gain DESC
LIMIT 5;


-- name: q08a_eta_drift_x_rain
-- Interaction: does rain make the same ETA drift more dangerous?
SELECT CASE WHEN eta_drift_min < 3 THEN '1) drift < 3 min'
            WHEN eta_drift_min < 6 THEN '2) drift 3-6 min'
            ELSE '3) drift >= 6 min' END                 AS eta_drift_band,
       CASE WHEN rain_mm_hr >= 2.5 THEN 'rain >= 2.5 mm/h' ELSE 'dry or light' END AS rain_band,
       COUNT(*)                                          AS matched_rides,
       ROUND(100.0 * SUM(is_cancelled) / COUNT(*), 2)    AS cancel_rate_pct,
       ROUND(CAST(100 * wilson_lo(SUM(is_cancelled), COUNT(*)) AS numeric), 2) AS ci_low_pct,
       ROUND(CAST(100 * wilson_hi(SUM(is_cancelled), COUNT(*)) AS numeric), 2) AS ci_high_pct
FROM rides
WHERE is_matched = 1
GROUP BY 1, 2
ORDER BY 1, 2;


-- name: q08b_surge_shock_x_rain
-- Driver 2 - surge pricing shock (% change in quoted price between request and assignment) x rain.
SELECT CASE WHEN surge_shock_pct < 5  THEN '1) shock < 5%'
            WHEN surge_shock_pct < 15 THEN '2) shock 5-15%'
            ELSE '3) shock >= 15%' END                   AS surge_shock_band,
       CASE WHEN rain_mm_hr >= 2.5 THEN 'rain >= 2.5 mm/h' ELSE 'dry or light' END AS rain_band,
       COUNT(*)                                          AS matched_rides,
       ROUND(100.0 * SUM(is_cancelled) / COUNT(*), 2)    AS cancel_rate_pct,
       ROUND(CAST(100 * wilson_lo(SUM(is_cancelled), COUNT(*)) AS numeric), 2) AS ci_low_pct,
       ROUND(CAST(100 * wilson_hi(SUM(is_cancelled), COUNT(*)) AS numeric), 2) AS ci_high_pct
FROM rides
WHERE is_matched = 1
GROUP BY 1, 2
ORDER BY 1, 2;


-- name: q09_deadhead_bands
-- Driver 3 - deadhead friction: the driver must travel pickup_distance before earning on a trip of
-- trip_distance. A ratio of 1.0 means "I drive as far to reach you as I would carry you".
SELECT CASE WHEN deadhead_ratio < 0.25 THEN '1) < 0.25'
            WHEN deadhead_ratio < 0.5  THEN '2) 0.25-0.5'
            WHEN deadhead_ratio < 1.0  THEN '3) 0.5-1.0'
            ELSE '4) >= 1.0 (pickup farther than the trip)' END AS deadhead_ratio_band,
       COUNT(*)                                          AS matched_rides,
       ROUND(100.0 * SUM(is_cancelled) / COUNT(*), 2)    AS cancel_rate_pct,
       ROUND(100.0 * SUM(CASE WHEN cancelled_by = 'driver' THEN 1 ELSE 0 END) / COUNT(*), 2) AS driver_cancel_pct,
       ROUND(CAST(100 * wilson_lo(SUM(is_cancelled), COUNT(*)) AS numeric), 2) AS ci_low_pct,
       ROUND(CAST(100 * wilson_hi(SUM(is_cancelled), COUNT(*)) AS numeric), 2) AS ci_high_pct
FROM rides
WHERE is_matched = 1
GROUP BY 1
ORDER BY 1;


-- name: q10_stage_timing
-- Early vs late cancellations. Late cancels (en route / after arrival) waste driver time and kilometres.
-- ASSUMPTION for wasted km: share of the pickup distance already driven when the cancel happens:
-- early 10%, en route 50%, after arrival 100%.
SELECT cancellation_stage, cancelled_by,
       COUNT(*)                                                         AS cancellations,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2)               AS pct_of_all_cancels,
       ROUND(AVG(cancel_delay_sec), 0)                                  AS avg_secs_after_assignment,
       ROUND(AVG(fare_quoted_assigned_inr), 0)                          AS avg_quoted_fare_inr,
       ROUND(SUM(pickup_distance_km *
            CASE cancellation_stage WHEN 'early_post_assignment' THEN 0.10
                                    WHEN 'en_route' THEN 0.50
                                    WHEN 'after_arrival' THEN 1.00 ELSE 0 END), 0) AS est_wasted_driver_km
FROM rides
WHERE is_cancelled = 1
GROUP BY cancellation_stage, cancelled_by
ORDER BY cancellations DESC;


-- name: q11_revenue_at_risk
-- Platform revenue at risk by pickup zone = take_rate x quoted fare of cancelled + no-driver-found rides.
-- Gross fare and platform revenue are shown separately: gross fare is NOT revenue.
WITH params AS (SELECT 0.20 AS take_rate)          -- PROJECT ASSUMPTION
SELECT r.pickup_zone,
       SUM(CASE WHEN r.is_cancelled = 1 OR r.ride_status = 'no_driver_found' THEN 1 ELSE 0 END) AS failed_requests,
       ROUND(SUM(CASE WHEN r.is_cancelled = 1 OR r.ride_status = 'no_driver_found'
                      THEN r.fare_quoted_assigned_inr ELSE 0 END) / 1000.0, 1)                AS gross_fare_at_risk_k_inr,
       ROUND(MAX(p.take_rate) * SUM(CASE WHEN r.is_cancelled = 1 OR r.ride_status = 'no_driver_found'
                      THEN r.fare_quoted_assigned_inr ELSE 0 END) / 1000.0, 1)                AS platform_revenue_at_risk_k_inr,
       ROUND(100.0 * SUM(CASE WHEN r.is_cancelled = 1 OR r.ride_status = 'no_driver_found'
                              THEN r.fare_quoted_assigned_inr ELSE 0 END)
                   / SUM(r.fare_quoted_assigned_inr), 2)                                      AS pct_of_quoted_fare_at_risk
FROM rides r CROSS JOIN params p
GROUP BY r.pickup_zone
ORDER BY platform_revenue_at_risk_k_inr DESC;


-- name: q12_history_signal
-- Rider/driver history is POINT-IN-TIME: only rides resolved before the request are counted.
-- Does past behaviour separate future behaviour?
SELECT 'rider'  AS who,
       CASE WHEN rider_prior_cancel_rate_smoothed < 0.10 THEN '1) < 10%'
            WHEN rider_prior_cancel_rate_smoothed < 0.15 THEN '2) 10-15%'
            WHEN rider_prior_cancel_rate_smoothed < 0.25 THEN '3) 15-25%'
            ELSE '4) >= 25%' END AS smoothed_history_rate,
       COUNT(*) AS matched_rides,
       ROUND(100.0 * SUM(is_cancelled) / COUNT(*), 2) AS cancel_rate_pct
FROM rides WHERE is_matched = 1 GROUP BY 2
UNION ALL
SELECT 'driver',
       CASE WHEN driver_prior_cancel_rate_smoothed < 0.06 THEN '1) < 6%'
            WHEN driver_prior_cancel_rate_smoothed < 0.10 THEN '2) 6-10%'
            WHEN driver_prior_cancel_rate_smoothed < 0.20 THEN '3) 10-20%'
            ELSE '4) >= 20%' END,
       COUNT(*), ROUND(100.0 * SUM(is_cancelled) / COUNT(*), 2)
FROM rides WHERE is_matched = 1 GROUP BY 2
ORDER BY 1, 2;


-- name: q13_worst_routes
-- Route level: worst pickup -> drop pairs with at least 250 requests.
SELECT pickup_zone, drop_zone,
       COUNT(*)                                       AS requests,
       ROUND(100.0 * SUM(is_cancelled) / COUNT(*), 2) AS cancel_rate_pct,
       ROUND(CAST(100 * wilson_lo(SUM(is_cancelled), COUNT(*)) AS numeric), 2) AS ci_low_pct,
       ROUND(CAST(100 * wilson_hi(SUM(is_cancelled), COUNT(*)) AS numeric), 2) AS ci_high_pct,
       ROUND(AVG(trip_distance_km), 1)                AS avg_trip_km
FROM rides
GROUP BY pickup_zone, drop_zone
HAVING COUNT(*) >= 250
ORDER BY cancel_rate_pct DESC
LIMIT 10;


-- name: q14_weekly_trend
-- Weekly trend through the monsoon (week starting Monday).
SELECT request_week,
       COUNT(*)                                       AS requests,
       ROUND(100.0 * SUM(is_cancelled) / COUNT(*), 2) AS cancel_rate_pct,
       ROUND(100.0 * SUM(CASE WHEN rain_mm_hr >= 2.5 THEN 1 ELSE 0 END) / COUNT(*), 2) AS pct_requests_in_rain
FROM rides
GROUP BY request_week
ORDER BY request_week;


-- name: q15_airport_vs_city
-- Kempegowda Airport: long deadhead and long, empty-return trips. Compare with the rest of the city.
SELECT CASE WHEN pickup_zone = 'Kempegowda Airport' THEN 'Airport pickups'
            WHEN drop_zone   = 'Kempegowda Airport' THEN 'Airport drop-offs (driver returns empty)'
            ELSE 'Other trips' END                       AS segment,
       COUNT(*)                                          AS matched_rides,
       ROUND(AVG(trip_distance_km), 1)                   AS avg_trip_km,
       ROUND(AVG(pickup_distance_km), 2)                 AS avg_pickup_km,
       ROUND(AVG(deadhead_ratio), 3)                     AS avg_deadhead_ratio,
       ROUND(100.0 * SUM(is_cancelled) / COUNT(*), 2)    AS cancel_rate_pct,
       ROUND(100.0 * SUM(CASE WHEN cancelled_by = 'driver' THEN 1 ELSE 0 END) / COUNT(*), 2) AS driver_cancel_pct
FROM rides
WHERE is_matched = 1
GROUP BY 1
ORDER BY 1;
