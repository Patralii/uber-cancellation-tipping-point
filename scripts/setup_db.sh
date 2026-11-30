#!/usr/bin/env bash
# Create the PostgreSQL database, schema and data.   Usage:  bash scripts/setup_db.sh
# Needs the `psql` and `createdb` commands (Postgres.app or `brew install postgresql@16`).
set -euo pipefail
DB="${DB_NAME:-uber_cancellation}"
cd "$(dirname "$0")/.."                       # project root, so sql/load.sql finds data/rides.csv

createdb "$DB" 2>/dev/null && echo "created database $DB" || echo "database $DB already exists (reusing it)"
psql -d "$DB" -v ON_ERROR_STOP=1 -f sql/schema.sql
psql -d "$DB" -v ON_ERROR_STOP=1 -f sql/load.sql
echo
echo "Done. Explore with:   psql -d $DB -f sql/analysis.sql"
echo "Point the dashboard at it:   export DATABASE_URL=postgresql+psycopg2://\$USER@localhost:5432/$DB"
