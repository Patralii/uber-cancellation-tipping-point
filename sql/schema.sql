-- =====================================================================
-- schema.sql  -  PostgreSQL schema for the SYNTHETIC Bengaluru rides data
-- Column order matches data/rides.csv exactly (load.sql relies on this).
-- Timestamps are naive local time (IST); no timezone conversion is needed.
-- =====================================================================
DROP TABLE IF EXISTS rides;

CREATE TABLE rides (
    ride_id                           text PRIMARY KEY,
    request_ts                        timestamp NOT NULL,
    request_date                      date      NOT NULL,
    request_week                      date      NOT NULL,   -- Monday of the request week
    request_month                     smallint  NOT NULL,
    request_hour                      smallint  NOT NULL CHECK (request_hour BETWEEN 0 AND 23),
    request_dow                       smallint  NOT NULL CHECK (request_dow BETWEEN 0 AND 6),  -- 0 = Monday
    is_weekend                        smallint  NOT NULL,
    rider_id                          text      NOT NULL,
    driver_id                         text,                  -- NULL if no driver was ever assigned
    pickup_zone                       text      NOT NULL,
    drop_zone                         text      NOT NULL,
    vehicle_type                      text      NOT NULL,
    payment_type                      text      NOT NULL,
    trip_distance_km                  numeric(7,2) NOT NULL,
    pickup_distance_km                numeric(7,2),          -- driver -> pickup (NULL if unmatched)
    deadhead_ratio                    numeric(8,3),          -- pickup_distance / trip_distance
    rain_mm_hr                        numeric(5,1) NOT NULL,
    rain_category                     text      NOT NULL,    -- none <0.1, light <2.5, moderate <7.5, heavy (project bins)
    eta_initial_min                   numeric(5,1) NOT NULL, -- ETA quoted at request
    eta_assigned_min                  numeric(5,1),          -- ETA once a driver was assigned
    eta_drift_min                     numeric(5,1),          -- eta_assigned - eta_initial
    surge_request                     numeric(3,1) NOT NULL, -- multiplier at request (1.0-2.0)
    surge_assigned                    numeric(3,1) NOT NULL, -- multiplier at assignment / timeout / cancel
    surge_shock_pct                   numeric(6,1) NOT NULL, -- (assigned/request - 1) * 100
    fare_quoted_request_inr           numeric(9,1) NOT NULL,
    fare_quoted_assigned_inr          numeric(9,1) NOT NULL,
    search_wait_sec                   integer   NOT NULL,    -- time spent searching (180 = timeout)
    assignment_ts                     timestamp,
    cancel_ts                         timestamp,
    completed_ts                      timestamp,
    resolved_ts                       timestamp,             -- when the ride's outcome became known
    cancel_delay_sec                  integer,               -- seconds after ASSIGNMENT (post-assignment cancels only)
    ride_status                       text      NOT NULL CHECK (ride_status IN ('completed','cancelled','no_driver_found')),
    cancelled_by                      text      CHECK (cancelled_by IN ('rider','driver')),
    cancellation_stage                text      CHECK (cancellation_stage IN
                                         ('searching','early_post_assignment','en_route','after_arrival')),
    fare_final_inr                    integer,               -- completed rides only
    is_cancelled                      smallint  NOT NULL,    -- 1 = ride_status 'cancelled' (by rider or driver)
    is_matched                        smallint  NOT NULL,    -- 1 = a driver was assigned
    rider_prior_rides                 integer   NOT NULL,    -- rides RESOLVED before this request
    rider_prior_cancels               integer   NOT NULL,
    rider_prior_cancel_rate_smoothed  numeric(7,4) NOT NULL,
    driver_prior_assigned             integer,
    driver_prior_cancels              integer,
    driver_prior_cancel_rate_smoothed numeric(7,4),
    -- internal-consistency rules: a bad load fails loudly instead of silently
    CHECK ( (ride_status = 'cancelled') = (is_cancelled = 1) ),
    CHECK ( (driver_id IS NOT NULL) = (is_matched = 1) ),
    CHECK ( (ride_status = 'cancelled') = (cancelled_by IS NOT NULL) ),
    CHECK ( (ride_status = 'cancelled') = (cancellation_stage IS NOT NULL) )
);

CREATE INDEX idx_rides_request_ts ON rides (request_ts);
CREATE INDEX idx_rides_zone       ON rides (pickup_zone);

-- ---------------------------------------------------------------------
-- Helper functions used by analysis.sql
-- ---------------------------------------------------------------------
-- Wilson 95% confidence interval for a proportion k/n (better than the
-- textbook +/-1.96*sqrt(p(1-p)/n) when n is small or p is near 0 or 1).
CREATE OR REPLACE FUNCTION wilson_lo(k double precision, n double precision)
RETURNS double precision LANGUAGE sql IMMUTABLE AS $$
  SELECT CASE WHEN n = 0 THEN NULL
         ELSE ((k/n + 1.9208/n) - 1.96*sqrt((k/n*(1-k/n) + 0.9604/n)/n)) / (1 + 3.8416/n) END
$$;

CREATE OR REPLACE FUNCTION wilson_hi(k double precision, n double precision)
RETURNS double precision LANGUAGE sql IMMUTABLE AS $$
  SELECT CASE WHEN n = 0 THEN NULL
         ELSE ((k/n + 1.9208/n) + 1.96*sqrt((k/n*(1-k/n) + 0.9604/n)/n)) / (1 + 3.8416/n) END
$$;

-- Binomial log-likelihood of k events in n trials at the best-fit rate k/n.
-- Used to find the "tipping point" as the best single split (see q07).
CREATE OR REPLACE FUNCTION binom_ll(k double precision, n double precision)
RETURNS double precision LANGUAGE sql IMMUTABLE AS $$
  SELECT CASE WHEN n = 0 THEN 0.0 ELSE
           (CASE WHEN k > 0     THEN k * ln(k / n)             ELSE 0.0 END) +
           (CASE WHEN n - k > 0 THEN (n - k) * ln((n - k) / n) ELSE 0.0 END)
         END
$$;
