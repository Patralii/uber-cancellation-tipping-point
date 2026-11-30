-- =====================================================================
-- load.sql  -  load data/rides.csv into the rides table.
-- Run from the PROJECT ROOT with psql (so the relative path resolves):
--     psql -d uber_cancellation -f sql/load.sql
-- \copy runs on the client side, so no superuser rights are needed.
-- Blank CSV fields become NULL.
-- =====================================================================
\copy rides FROM 'data/rides.csv' WITH (FORMAT csv, HEADER true)

-- Quick post-load sanity check (should print 60000 rows and a 2025-06 -> 2025-11 range)
SELECT COUNT(*) AS rows, MIN(request_ts) AS first_request, MAX(request_ts) AS last_request FROM rides;
