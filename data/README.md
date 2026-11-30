# Data

**`rides.csv` is SYNTHETIC.** It was produced by `generate_data.py` and is not Uber data, not scraped data and not calibrated to Uber's real numbers.
60,000 ride requests · 1 Jun to 30 Nov 2025 · 10 Bengaluru zones · 45 columns · about 16 MB.

## Regenerate (deterministic: same seed, same file)
```bash
python data/generate_data.py                    # default: 60,000 rides, seed 42
python data/generate_data.py --rides 20000 --seed 7 --out /tmp/small.csv
```

## How it is generated (summary; the code is the full specification)
1. **When:** daily volumes with a weekday/weekend hourly profile (morning and evening peaks); monsoon storm days by month (wettest September).
2. **Where:** pickup zone by hour (office zones peak in the evening, residential zones in the morning, the airport has a night bump); drop zone by a gravity rule; road distance = 1.35 x straight-line distance.
3. **Marketplace state:** congestion, demand pressure and supply tightness drive surge, ETA and driver pickup distance, so the four drivers are correlated, not independent.
4. **Outcome in three stages:** (a) no driver found, about 5%; (b) rider cancels while searching, about 4% of the rest; (c) cancellation after a driver is assigned, about 19%, from a logistic model of ETA drift (non-linear), surge shock, deadhead, rain, their interactions, vehicle, payment, time of day, rider and driver propensities, and unobserved noise. Intercepts are solved so the target rates hold.
5. **People:** 14,000 riders and 2,600 drivers with hidden propensities; drivers mostly work near their home zone.
6. **History:** computed afterwards with a strict point-in-time rule (only rides *resolved before* this request count). New riders/drivers start at a fixed prior in `ml/config.py`.

The coefficients are assumptions written in `generate_data.py` for transparency. No separate "answer key" or hidden-effects file exists. All outcome logic is in that one readable script.

## Columns
| Group | Columns |
|---|---|
| Keys, time | `ride_id`, `request_ts` (IST, naive), `request_date`, `request_week` (Monday), `request_month`, `request_hour`, `request_dow` (0 = Mon), `is_weekend` |
| People | `rider_id`, `driver_id` (empty if no driver was assigned) |
| Route | `pickup_zone`, `drop_zone`, `vehicle_type` (Auto, Go, Moto, Premier, XL), `payment_type` (UPI, Cash, Card, Wallet), `trip_distance_km` |
| Driver 3: deadhead | `pickup_distance_km`, `deadhead_ratio` (pickup / trip) |
| Driver 4: rain | `rain_mm_hr`, `rain_category` |
| Driver 1: ETA | `eta_initial_min` (quoted at request), `eta_assigned_min`, `eta_drift_min` (assigned minus quoted) |
| Driver 2: surge | `surge_request`, `surge_assigned` (both 1.0 to 2.0), `surge_shock_pct`, `fare_quoted_request_inr`, `fare_quoted_assigned_inr` |
| Timing | `search_wait_sec` (180 = timeout), `assignment_ts`, `cancel_ts`, `completed_ts`, `resolved_ts` (when the outcome became known), `cancel_delay_sec` (seconds after assignment) |
| Outcome | `ride_status` (completed / cancelled / no_driver_found), `cancelled_by` (rider / driver), `cancellation_stage` (searching / early_post_assignment / en_route / after_arrival), `fare_final_inr`, `is_cancelled`, `is_matched` |
| History (point-in-time) | `rider_prior_rides`, `rider_prior_cancels`, `rider_prior_cancel_rate_smoothed`, `driver_prior_assigned`, `driver_prior_cancels`, `driver_prior_cancel_rate_smoothed` |

Blank = not applicable (for example, a ride with no driver has no `eta_assigned_min`).

## Definitions
- **Cancellation:** `ride_status = 'cancelled'` (rider or driver, any stage). **No-driver-found** is *not* a cancellation, but is part of "failed fulfilment".
- **Model target:** `is_cancelled` among `is_matched = 1` rides. Stage, `cancelled_by` and every post-outcome field are **never** model inputs.

## Limitations
Simulated mechanisms, invented magnitudes, simplified rain and driver availability. See `CASE_STUDY.md` sections 2, 8 and 9.
