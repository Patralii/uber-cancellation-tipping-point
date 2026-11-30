# The Cancellation Tipping Point: Bengaluru Ride-Cancellation Intelligence

> **Read this first.** Every ride in this project is **synthetic**: simulated by `data/generate_data.py`.
> It is *not* Uber data and was not calibrated to Uber's real numbers. The simulator encodes plausible mechanisms
> (traffic, monsoon rain, surge, driver deadhead) so the SQL, modelling and dashboard skills can be practised honestly.
> Section 9 spells out what this means for the conclusions.

---

## 1. Business problem and questions

Every cancelled ride is a rider who did not get where they were going, a driver who burned fuel and time, and a platform that
earned nothing. Bengaluru is a hard market for this: congestion corridors (Silk Board, ORR-Bellandur), a monsoon that floods
roads, far-flung tech parks (Whitefield, Electronic City) and an airport roughly 40 km out.

Public reporting supports the premise (context only, not calibration targets):

- A Deccan Herald report listed cancellations and surcharges among the top consumer grievances about ride-hailing in Bengaluru.
- The 2025 Motor Vehicle Aggregator Guidelines (MoRTH, July 2025), as reported by Business Standard and Deccan Herald, allow surge up to
  2x the base fare, set a cancellation penalty of 10% of the fare capped at ₹100, and require at least 80% of the fare to go to
  own-vehicle drivers.
- In October 2022 the Karnataka Transport Department ordered Uber, Ola and Rapido to stop app-based auto services after overcharging complaints.

**Questions the project answers**

1. Where and when do cancellations happen?
2. Which operating conditions go with cancellations (ETA drift, surge shock, driver deadhead, monsoon rain), and how do they interact?
3. How much *platform revenue* (not gross fare) is at risk?
4. Can we estimate a single ride's cancellation risk using only information available when a driver is assigned?
5. What could the platform do, and what evidence is needed before claiming that action works?

---

## 2. Dataset and assumptions register

**One canonical file, `data/rides.csv`** (60,000 ride requests, 1 Jun to 30 Nov 2025, 10 Bengaluru zones, 45 columns). SQL, model training
and the dashboard all read this same file (or its PostgreSQL copy). It is regenerated deterministically (`seed=42`): re-running the
generator reproduces the file byte for byte.

**Zones:** ORR-Bellandur, Silk Board, Whitefield, Kempegowda Airport, Koramangala, Indiranagar, Electronic City, HSR Layout, Majestic, Jayanagar.

### The four interacting drivers (how they are simulated)

| Driver | Column(s) | Definition | Simulated mechanism |
|---|---|---|---|
| ETA delay drift | `eta_drift_min` | ETA of the assigned driver minus the ETA quoted at request (minutes) | Longer when the zone is congested, supply is thin, the pickup is far, and it rains |
| Surge pricing shock | `surge_shock_pct` | % change in the price multiplier between request and assignment; multipliers capped at 2.0x | Rises with demand pressure and rain |
| Driver / deadhead friction | `pickup_distance_km`, `deadhead_ratio` | km the driver must drive to reach the pickup, and that distance divided by the trip distance | Larger in poorly supplied zones, at peaks and in rain; short trips with far pickups give ratios above 1 |
| Monsoon rain | `rain_mm_hr`, `rain_category` | Rain intensity at request; bins none < 0.1, light < 2.5, moderate < 7.5, heavy mm/h (project-defined) | Seasonal storm days (wettest in September), mostly afternoon/evening, higher in waterlogging-prone zones |

Rain does not only act on its own. It also lengthens ETAs, raises surge and thins supply, and the cancellation model adds interaction terms
(rain makes the same ETA drift and the same surge shock more damaging). That is what "interacting" means here.

### Funnel and definitions

| Term | Definition |
|---|---|
| `completed` | Trip finished |
| `cancelled` | Rider or driver ended the request: while still searching, early after match (under 2 min), en route, or after the driver arrived |
| `no_driver_found` (NDF) | Search timed out after 180 s. **Not** counted as a cancellation, but counted in *failed fulfilment* and in revenue at risk |
| Cancellation rate | cancellations / requests |
| Failed-fulfilment rate | (cancellations + NDF) / requests |
| Matched ride | A driver was assigned. **This is the ML population**, because ETA drift and deadhead only exist once a driver is assigned |

The prediction moment is **the instant a driver is assigned**: the rider has been quoted, a driver has been chosen, and the outcome is unknown.

### Rider and driver history (point-in-time)

Each ride carries counts of the rider's and driver's earlier rides and cancellations. A past ride counts **only if it was resolved strictly
before the current request** (`resolved_ts < request_ts`), so a ride still in progress never leaks its outcome. New riders and drivers have no
evidence, so their smoothed rate equals a **fixed prior** (14% for riders, 8.5% for drivers) that is a constant, not computed from the data (computing it
from the whole dataset would quietly leak the future). With evidence the rate is `(cancels + k x prior) / (rides + k)`, k = 8 for riders and 15 for drivers.
`ml/leakage_checks.py` re-derives history for 300 random rides by brute force and finds **0 mismatches**.

### Assumptions register

| # | Assumption | Where | Effect if wrong |
|---|---|---|---|
| A1 | All rides are simulated; coefficients are invented | `generate_data.py` | No finding transfers to real Uber operations |
| A2 | Overall cancel rate about 21%, NDF about 5% | generator calibration targets | Rates are illustrative |
| A3 | Rain is the same city-wide per day with a zone intensity multiplier | generator | Real storms are far more local |
| A4 | Drivers are not modelled as busy: one driver can appear on overlapping rides | generator | History features would differ slightly |
| A5 | Fares follow an invented rate card (`ml/config.py: FARE_CARD`) | generator | Absolute rupee figures are illustrative |
| A6 | Surge floor 1.0x (the guidelines reportedly allow down to 0.5x) | generator | No sub-1.0 prices |
| A7 | Platform take rate **20%** | `ml/config.py` | Revenue-at-risk scales linearly (see section 6) |
| A8 | Wasted driver km = 10% / 50% / 100% of pickup distance for early / en-route / after-arrival cancels | `analysis.sql` q10 | Only changes the wasted-km estimate |
| A9 | Intervention cost ₹2 per flagged ride; save rate 15% | `ml/config.py` | **Drives the impact scenario entirely; unmeasured** |

---

## 3. SQL analysis (Part 1)

15 PostgreSQL queries in `sql/analysis.sql`, each with a metric definition at the top. All counts and rates below come from running them on the
full dataset. Intervals are Wilson 95% intervals (the ordinary `p +/- 1.96 x sqrt(p(1-p)/n)` interval misbehaves when n is small or p is near 0 or 1).

**Funnel (q01).** 73.9% of requests complete, 20.9% are cancelled and 5.1% end with no driver found, so **26.1% of requests never become a trip**.

**Where (q02).** Silk Board has the highest cancellation rate at **25.5% (CI 24.4 to 26.6%)**, then ORR-Bellandur at **24.0% (23.1 to 25.0%)**. The best zones
(Jayanagar 18.5%, Indiranagar 18.7%) sit at the bottom, and the two worst intervals do not overlap the best. Whitefield and the Airport have the highest
**no-driver-found** rates (6.7% and 8.4%), a supply problem rather than a cancellation problem.

**When (q03, q14).** Cancel rates sit at about 16% to 19% from midnight to early afternoon, then jump to **24% to 26% in the 17:00 to 21:00 evening peak** (peak 25.9% at 18:00), when demand, surge and traffic all rise together. Weekly rates range from about 19% to 23% through the monsoon.

**Rain (q05).** Cancel rate among matched rides: **17.6%** with no rain, **19.2%** light, **35.0%** moderate (2.5 to 7.5 mm/h) and **42.6%** heavy. Average ETA drift rises from 1.5 min
(no rain) to 3.4 and 4.8 min, and surge shock from 3.8% to 16.7% and 13.1%.

**The tipping point (q06, q07).** The cancel rate climbs steadily with ETA drift, from about 12% when the driver is early or on time to over 40% beyond 10 minutes.
To avoid eyeballing a chart, q07 searches every cut-off for the one that best separates two cancellation rates (binomial log-likelihood gain, a likelihood-ratio style change-point; each side must contain 500+ rides):

| Cut-off (ETA drift at or above) | Rate below | Rate at or above | Ratio |
|---|---|---|---|
| **6 min (best)** | **14.6%** | **40.6%** (CI 39.6 to 41.6%) | 2.8x |
| 5 min | 14.2% | 37.7% | 2.7x |
| 7 min | 15.2% | 42.9% | 2.8x |

The curve is smooth, so neighbours are almost as good: read **"about 6 minutes"** as the point where trouble becomes substantial, not as a cliff. (It is a descriptive change-point, not a significance test, because
searching over cut-offs makes any p-value optimistic. In this synthetic data the steepening is built into the simulator, so recovering it validates the method, not the world.)

**Interactions (q08a, q08b).** Rain multiplies the damage of every driver:

| Condition | Dry / light rain | Rain at or above 2.5 mm/h |
|---|---|---|
| ETA drift under 3 min | 13.0% | 22.4% |
| ETA drift 3 to 6 min | 20.1% | 36.1% |
| ETA drift 6 min or more | 38.1% | **65.3%** (n = 806) |
| Surge shock under 5% | 16.1% | 24.3% |
| Surge shock 15% or more | 26.4% | 43.5% |

**Deadhead (q09).** Cancel rate rises from 14.9% (pickup under a quarter of the trip) to **40.6%** when the driver must drive farther to reach the rider than the trip itself (ratio 1.0 or more), and driver-initiated cancels rise from 7.2% to 21.7%.

**Early vs late (q10).** **51.8% of cancellations happen after the driver is already en route or has arrived**: wasted driver time and kilometres. 18.1% happen while the rider is still searching.

**Revenue at risk (q11).** Gross fare of failed requests is ₹52.96 lakh; at the 20% take-rate assumption, **platform revenue at risk is ₹10.59 lakh**. Failed requests carry about 27% of all quoted fare. The largest zone amounts are Whitefield (₹1.52 L), Airport (₹1.50 L) and ORR-Bellandur (₹1.46 L); Whitefield and the Airport rank high because long trips and NDF raise their fares at risk.

**History (q12).** Riders with high past cancellation rates cancel more (27.1% above a 25% smoothed rate vs 15.8% below 10%) and likewise for drivers (33.2% vs 15.7%), so history carries signal without being a giveaway.

**Airport (q15).** Airport pickups cancel *less* than average (16.6%); drop-offs, where the driver returns empty, cancel slightly more (20.5% vs 18.8% elsewhere). The airport's main problem in this data is
getting a driver at all (8.4% NDF), not cancellations.

> **How these were verified.** PostgreSQL was not available in the environment where this was built. The same queries were executed against SQLite with the three helper functions
> re-implemented in Python, and key outputs (zone rates and CIs, the tipping point, revenue at risk, stage counts) were matched against independent pandas code in `tests/test_sql_sqlite.py`.
> This validates the logic and the formulas; PostgreSQL-specific syntax still needs one run on your machine (README, step 5).

---

## 4. Machine-learning methodology (Part 3)

### Target and population
`is_cancelled = 1` (rider or driver, any stage) among **matched rides**: 54,645 rides, 18.9% cancelled. Rides cancelled while searching and no-driver-found rides are excluded from the model
because the quantities the model needs (assigned ETA, pickup distance) never existed for them. They remain in the SQL and revenue metrics.

### Features included, excluded and why
Included (22): `trip_distance_km`, `pickup_distance_km`, `deadhead_ratio`, `eta_initial_min`, `eta_assigned_min`, `eta_drift_min`, `surge_request`, `surge_assigned`, `surge_shock_pct`,
`fare_quoted_assigned_inr`, `rain_mm_hr`, `hour_sin`, `hour_cos`, `is_weekend`, rider history (2), driver history (2), and categorical `pickup_zone`, `drop_zone`, `vehicle_type`, `payment_type`.

Excluded on purpose (the full list with reasons lives in `ml/config.py: EXCLUDED_FIELDS`, and a test requires every dataset column to be classified):

| Field(s) | Reason |
|---|---|
| `cancellation_stage`, `cancelled_by`, `cancel_ts`, `cancel_delay_sec`, `resolved_ts`, `completed_ts`, `ride_status` | Known only after the outcome |
| `fare_final_inr` | Exists only for completed rides |
| `ride_id`, `rider_id`, `driver_id` | Identifiers: the model could memorise individuals |
| `request_ts` and date parts | Used only to order and split time |
| `search_wait_sec` | Partly outcome-linked and not available at the prediction moment |

### Chronological split
```
1 Jun ........................ 25 Sep | 25 Sep .. 15 Oct | 16 Oct ........ 30 Nov
 fit slice (34,949 rides)             | calibration/     | TEST (13,528 rides)
 tuning: forward-chaining CV (4 folds)| threshold slice  | untouched until evaluate.py
                                      | (6,168 rides)    |
```
No random split: shuffling would let the model learn from the future. Imputation, scaling and one-hot encoding sit inside the scikit-learn `Pipeline`, so they are fitted on training rows only (a test confirms that the scaler's mean equals the fit-slice mean, not the all-data mean).

### Models
Logistic regression (tuned `C`) and gradient boosting (**XGBoost when installed and working; otherwise scikit-learn's HistGradientBoosting, the same model family**). Hyper-parameters were tuned with `TimeSeriesSplit` inside the fit slice, scored by ROC-AUC.
Probabilities are **isotonic-calibrated** on the later calibration slice. The deployed model is the one with the higher AUC on that slice (never the test set).

> **Which backend produced the shipped numbers?** The environment this package was built in had no XGBoost, so the shipped `artifacts/` were trained with the HistGradientBoosting fallback
> (recorded as `gbm_backend` in `artifacts/train_report.json` and shown in the dashboard). After `pip install -r requirements.txt` on your machine, `python -m ml.train && python -m ml.evaluate`
> retrains with real XGBoost and refreshes every number in the app. Expect small changes, not different conclusions.

### Results on the untouched test period (16 Oct to 30 Nov, 13,528 rides, 18.9% cancelled)

| Model | ROC-AUC (95% bootstrap CI) | PR-AUC (base rate 0.189) | Brier | Precision / Recall / F1 at its cost threshold |
|---|---|---|---|---|
| **Logistic regression (deployed)** | **0.712 (0.700 to 0.723)** | 0.404 (0.383 to 0.424) | 0.1353 | 0.35 / 0.53 / 0.42 at 19% |
| Gradient boosting (HistGradientBoosting) | 0.707 (0.694 to 0.719) | 0.396 (0.375 to 0.417) | 0.1362 | 0.37 / 0.51 / 0.43 at 18% |

Confusion matrix of the deployed model at its 19% threshold: 8,462 true negatives, 2,512 false positives, 1,190 false negatives, 1,364 true positives.

**Findings**

- **Performance is modest and honest (AUC about 0.71).** The simulator injects large irreducible noise, as real behaviour has. No single feature exceeds AUC 0.67, and a model trained on shuffled labels scores 0.50 on average (checked).
- **The two models are statistically indistinguishable** (intervals overlap almost entirely). Boosting did not beat logistic regression because the simulated outcome is mostly additive on the log-odds scale plus noise, so there is little non-linear structure for trees to find. On real data this ordering could differ.
- **Calibration** is good before and after (Brier 0.1348 raw vs 0.1353 calibrated on test; isotonic helped on the validation slice, 0.1313 to 0.1297, and was neutral on test). Calibrated probabilities matter because the cost model multiplies them by money.
- **A fixed 0.5 threshold is the wrong tool**: at 0.5 the deployed model has precision 0.66 but recall 0.14, because only 19% of rides cancel. The threshold is therefore chosen from costs (section 6).
- **Importance (grouped permutation, AUC lost when a group is shuffled):** ETA drift 0.050, driver history 0.024, vehicle type 0.018, driver deadhead 0.017, rider history 0.015, surge shock 0.013, zones 0.006, rain 0.001. Rain's low *direct* importance is expected: its effect travels through ETA drift, surge shock and deadhead, which the model sees. This is exactly why importance must not be read as "rain doesn't matter".
- **Mild distribution shift:** the test period is drier (4.3% of matched rides in rain of 2.5 mm/h or more, versus 5.5% in training), as the monsoon fades; performance still held.

**Explanations.** Global: grouped permutation importance. Local (Predict tab): each feature group is swapped for a typical value and the ride re-scored, a transparent what-if rather than SHAP. SHAP is a good upgrade if you switch to XGBoost; `shap.TreeExplainer` works directly on the booster inside the pipeline.

### Leakage and validity checks (`python -m ml.leakage_checks`, all pass)
No excluded or ID field is a model input · every dataset column is explicitly classified · fit < calibration < test in time · history re-derived by brute force for 300 rides (0 mismatches) · new riders start at the fixed prior · shuffled-label model averages AUC 0.50 · no single feature has AUC above 0.8 · scaler statistics come from training rows only.

---

## 5. Uncertainty

- **Rates** carry Wilson 95% intervals everywhere (SQL and dashboard). Zone differences of a few points between neighbours inside overlapping intervals should not be treated as rankings.
- **Model metrics** carry 300-resample bootstrap intervals over test rides. They capture sampling noise only, not simulator misspecification, which is the bigger unknown.
- **The tipping point** is a change-point estimate on a smooth curve; adjacent cut-offs (5 to 7 min) are nearly as good.
- **Revenue at risk** scales linearly with the take rate: ₹5.3 L at 10%, ₹7.9 L at 15%, **₹10.6 L at 20%**, ₹13.2 L at 25%.
- All uncertainty here is conditional on the synthetic process being right.

---

## 6. Cost model and the 20% take rate

**What was verified.** Multiple news outlets (Business Standard, Deccan Herald, others) report that the 2025 Motor Vehicle Aggregator Guidelines say own-vehicle drivers must receive **at least 80%** of the fare.
That would cap the aggregator's retained share at **about 20% for that driver type**. I read these secondary reports; **I did not verify the provision against the primary MoRTH document**, and I did **not**
verify that it applies to Uber in Karnataka (states adopt the guidelines, and Uber has used different commission models by vehicle type, for example subscription-style pricing for autos).

**Therefore 20% is a project assumption**, informed by that ceiling, not a legal requirement and not Uber's actual take. It is a single adjustable number in `ml/config.py` and a slider in the dashboard.

**Calculation (shown step by step in the dashboard's Model & impact tab):**

```
platform revenue at risk = take rate x quoted fare of cancelled + no-driver-found requests          (gross fare is never called revenue)

intervention net value   = save rate x take rate x fare of flagged rides that really cancelled
                           - cost per flag x number of flagged rides
```

Default scenario on the test period (threshold 19%, cost ₹2/flag, **save rate 15% assumed**): 3,876 rides flagged, of which 1,364 would have cancelled
(₹4.56 lakh gross fare, ₹0.91 lakh platform share); recovered revenue ₹13,678, spend ₹7,752, **net ₹5,926 over 46 days**. The **break-even save rate is 8.5%**.
That number is the real message: the model says *who is at risk*; whether acting helps depends on a save rate that nothing in this dataset measures. A predicted cancellation is not a preventable cancellation.

The flag threshold is chosen by maximising net value on the calibration slice (about 19%, near the theoretical break-even `cost / (save rate x take rate x fare)`), not by default 0.5.

---

## 7. Proposed switchback A/B test

**Why switchback?** Riders and drivers in a zone share one marketplace. Treating some riders and not their neighbours leaks effects through driver supply (a rescued ride removes a driver from the pool), so user-level randomisation is biased. Randomise **time-by-zone blocks** instead.

| Item | Design |
|---|---|
| Intervention (examples) | Proactive "your driver is delayed, re-match?" prompt at ETA drift >= 4 min; or closer-driver re-dispatch for flagged rides |
| Unit of randomisation | Zone x 2-hour block (about 10 zones x 12 blocks x 7 days per week) |
| Assignment | Each block randomly gets treatment (model-flagged rides get the action) or control; balanced by zone, weekday and hour (stratified or Latin-square) |
| Carry-over control | Drop the first 10 minutes of each block (washout); blocks no shorter than the typical ride-resolution time |
| Primary metric | Cancellation rate among matched rides; secondary: completed trips per request, platform revenue per request, driver idle minutes |
| Guardrails | Rider ETA at pickup, driver acceptance rate, NDF rate, support contacts, fairness splits by zone and vehicle type |
| Analysis | Block-level difference in means or a regression with zone, hour and day fixed effects and standard errors clustered by block |
| Duration and power | Choose the minimum detectable effect first, then run a simulation on historical block variability to size the number of weeks; avoid monsoon-peak-only windows or stratify by rain |
| Stop rules | Pre-registered; stop early only for a guardrail breach |
| Success | The measured save rate beats the break-even save rate (section 6) with enough margin to cover model drift and operating cost |

---

## 8. Limitations, fairness, privacy and unintended effects

- **Synthetic data** (see section 9). The mechanisms are plausible, the magnitudes are not measurements.
- **Simplifications:** drivers are not modelled as busy, rain varies by zone only through a multiplier, no fraud or collusion, no driver-side incentives.
- **Population:** the model scores matched rides only. It cannot predict no-driver-found or search-stage cancels (a different problem).
- **Fairness and proxies:** zone, payment type and vehicle type can correlate with rider income or neighbourhood. Using them to *withhold* service or alter prices would need a fairness review. Check flag rates and intervention outcomes by zone, vehicle and payment type, and prefer interventions that *help* flagged riders (extra support, a faster driver) over ones that penalise them.
- **Driver history:** a driver's cancellation rate is partly caused by the rides they are dispatched (far pickups, short trips). Penalising drivers on it risks punishing those given worse rides. Use it as a risk signal, not a performance score.
- **Privacy:** real deployments would process pseudonymous IDs and location. This project uses none, and keeps IDs out of the model by design. Retain only what is needed and aggregate for dashboards.
- **Unintended effects:** a re-match prompt could increase cancellations by suggesting cancelling; early flags could shift riders to competitors; fewer cancellations may mean more rides with long waits, which riders also dislike. Hence the guardrail metrics.
- **Drift:** monsoon vs dry season changes the mix of conditions (already visible between train and test). Monitor calibration and re-train on a schedule.

---

## 9. What can and cannot be concluded

**Can:** that the SQL, change-point, modelling, leakage-control and cost-accounting pipeline is correct and reproducible; that predictions are point-in-time safe; how a cost-based threshold and a break-even save rate frame an intervention decision.

**Cannot:** that Silk Board or ORR-Bellandur really cancel at these rates; that a 6-minute ETA drift is Uber's real tipping point; that rain, surge or deadhead have these effect sizes; that the model's AUC of 0.71 would hold on real data; that an intervention would save any cancellations; or
that 20% is Uber's take. The patterns found in section 3 were *put into the simulator*, so finding them shows the analysis works, not that the world behaves this way. With real ride logs, the same code would produce findings that deserve to be tested.

---

## Sources

- Business Standard, Govt permits surge fares of up to 2x base rate for cab aggregators (July 2025), `business-standard.com/india-news/cab-aggregators-surge-pricing-rapido-uber-ola-125070200228_1.html`
- Deccan Herald, what the new ride-hailing rules mean (2025), `deccanherald.com/india/explained-safety-security-welfare-what-the-new-ride-hailing-rules-mean-3614987`
- Insights on India, Motor Vehicle Aggregator Guidelines (MVAG) 2025 summary, `insightsonindia.com/2025/07/04/motor-vehicle-aggregator-guidelines-mvag-2025`
- Deccan Herald, ride-hailing woes: cancellations, surcharges top consumer grievances, `deccanherald.com/india/karnataka/bengaluru/ride-hailing-woes-cancellations-surcharges-top-consumer-grievances-2-3163446`
- Business Standard (Oct 2022), Uber and Ola reduce auto-rickshaw fares after Karnataka government notice, `business-standard.com/article/companies/uber-ola-reduce-auto-rickshaw-service-fare-after-karnataka-govt-ban-122100701084_1.html`

These are secondary news reports; check the primary MoRTH guideline text before relying on any specific provision.
