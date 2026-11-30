# The Cancellation Tipping Point

🚀 **Live App:** [Open Dashboard]([(https://uber-cancellation-tipping-point.streamlit.app/))

**Bengaluru ride-cancellation intelligence: SQL analysis + one interactive dashboard + a cancellation-risk model.**

> **All data is synthetic.** The 60,000 rides are simulated (`data/generate_data.py`). This is *not* Uber data, and no number here describes real Uber operations.

![KPI cards preview](docs/kpi_cards_preview.png)
*Static preview of the dashboard's KPI cards, rendered during development (the live cards are interactive and follow your filters).*

## What you get

| Part | What it does | Where |
|---|---|---|
| 1. SQL analytics | 15 PostgreSQL queries: where/when cancellations happen, the four drivers and their interactions, early vs late cancels, platform revenue at risk, a likelihood-based "tipping point" | `sql/` |
| 2. Command Center | **One** dark, Uber-inspired Streamlit app with 4 tabs: Overview, Explore, Predict, Model & impact | `app.py`, `dashboard/` |
| 3. Cancellation model | Logistic regression vs XGBoost, chronological split, calibration, cost-based threshold, leakage checks | `ml/` |

The four simulated drivers: **ETA drift**, **surge shock**, **driver deadhead**, **monsoon rain**. The 10 zones include ORR-Bellandur, Silk Board, Whitefield and Kempegowda Airport. The detailed story, assumptions and limits are in [`CASE_STUDY.md`](CASE_STUDY.md).

---

## Setup (macOS, VS Code, Python virtual environment)

You need **Python 3.11 or newer** (built and tested on 3.12). Check with `python3 --version`. If it is older: `brew install python@3.12`.

### 1. Extract the folder
Double-click `uber-cancellation-tipping-point.zip` in Finder, or in Terminal:
```bash
cd ~/Downloads
unzip uber-cancellation-tipping-point.zip
cd uber-cancellation-tipping-point
code .          # opens the folder in VS Code (VS Code: Cmd+Shift+P, "Shell Command: Install 'code' command")
```
*Why:* every command below must run **inside this folder**, because the code finds its data files by relative path.

### 2. Create and activate a virtual environment
```bash
python3 -m venv .venv
source .venv/bin/activate          # your prompt now starts with (.venv)
```
*Why:* a virtual environment is a private box of Python packages for this project, so it cannot clash with other projects. In VS Code choose it with Cmd+Shift+P, "Python: Select Interpreter", `.venv`.

### 3. Install the packages
```bash
pip install -r requirements.txt
```
*Why:* `requirements.txt` lists the exact libraries (pandas, scikit-learn, XGBoost, Streamlit, Plotly...). If `import xgboost` later complains about `libomp`, run `brew install libomp`.

### 4. Retrain the model with real XGBoost
```bash
python -m ml.train && python -m ml.evaluate
```
*Why:* the dashboard reads these model files, so do this **before** opening it. The model files shipped in `artifacts/` were trained where XGBoost was not installed, so they used scikit-learn's HistGradientBoosting (same model family; the app labels which one was used). Retraining switches to true XGBoost and refreshes every number in the app. Takes about 1 to 2 minutes; the code falls back automatically if XGBoost is missing or incompatible.

### 5. (Optional) Set up PostgreSQL for the SQL part
Install PostgreSQL (for example [Postgres.app](https://postgresapp.com) or `brew install postgresql@16 && brew services start postgresql@16`), then:
```bash
bash scripts/setup_db.sh                       # creates DB "uber_cancellation", applies sql/schema.sql, loads data/rides.csv
psql -d uber_cancellation -f sql/analysis.sql  # runs all 15 analysis queries
export DATABASE_URL=postgresql+psycopg2://$USER@localhost:5432/uber_cancellation
```
*Why:* `sql/schema.sql` defines the table (with consistency checks that fail loudly on bad data), `sql/load.sql` copies the CSV in, `sql/analysis.sql` holds the queries. The `export` line only affects the current Terminal window, so run the dashboard (step 7) in that same window. Skip this whole step to use the CSV. If PostgreSQL is unreachable the app **falls back to the CSV** and says so in the sidebar. A password, if your setup needs one, belongs in your own shell environment: never in a file or in git. `.env.example` shows the format.

### 6. Run the tests
```bash
python -m ml.leakage_checks                    # 9 PASS lines
python -m unittest discover -s tests -t . -v   # 28 tests, expect OK
```
*Why:* confirms the data, model and SQL logic are healthy on your machine before you open the dashboard. `bash scripts/run_pipeline.sh` rebuilds everything from scratch (data, model, evaluation, checks, tests) in one go.

### 7. Run the dashboard (last)
```bash
streamlit run app.py
```
Your browser opens at http://localhost:8501. Check the sidebar: **Data source: PostgreSQL** (if you did step 5) or **CSV file**. Stop with Ctrl+C.

---

## What was tested (and what was not)

Built and tested on Python 3.12.3 / Linux. Results of the last full run:

| Area | Result |
|---|---|
| Dataset | 28 automated tests pass: unique keys, status/NULL consistency, surge within 1.0 to 2.0x, derived fields match, timestamps ordered, history starts at fixed prior, generator deterministic (identical file on rerun), no answer-key files |
| Leakage | 9 checks pass: no outcome/ID fields as inputs, chronological split, history re-derived by brute force for 300 rides with 0 mismatches, shuffled-label model scores AUC 0.50, scaler fit on training rows only |
| Model | Test AUC 0.712 (95% CI 0.70 to 0.72) on 13,528 untouched later rides; probabilities valid; risk rises with ETA drift |
| SQL logic | All 15 queries run end to end; zone rates + Wilson CIs, tipping point, revenue at risk, stage counts **match independent pandas code** |
| Dashboard code | App script executes end to end (all 16 charts, KPI cards, filters, 3 prediction scenarios, extreme inputs, empty-filter handling) |
| KPI cards | HTML/CSS rendered to an image to check visuals (the preview above) |

**Not tested in the build environment (please check once on your Mac):**

- **PostgreSQL itself:** no server was available. SQL was verified on SQLite with identical logic; Postgres-specific syntax (functions in `schema.sql`, `\copy`) is standard but unrun. If something errors, it is most likely there.
- **Real Streamlit + Plotly rendering:** neither library could be installed there (no internet). The app was executed with stand-in modules, which proves the Python logic but not Plotly option names or the page layout. If a chart looks off or errors, tell me the message and it is a quick fix.
- **XGBoost:** shipped model files used the scikit-learn fallback (see step 4).

## Repository structure
```
uber-cancellation-tipping-point/
├── app.py                  # the ONE Streamlit dashboard
├── dashboard/              # analytics (pure pandas), KPI cards, theme/CSS
├── ml/                     # config, features, train, evaluate, leakage checks, economics
├── sql/                    # schema.sql, load.sql, analysis.sql
├── data/                   # rides.csv (synthetic), generate_data.py, README.md (data dictionary)
├── artifacts/              # trained models + metrics (small; rebuilt by ml.train / ml.evaluate)
├── scripts/                # setup_db.sh, run_pipeline.sh
├── tests/                  # 28 tests (data, SQL vs pandas, ML + leakage, dashboard smoke)
├── docs/                   # KPI preview image
├── CASE_STUDY.md           # methodology, findings, assumptions, A/B design, limits
├── requirements.txt  .gitignore  .env.example  .streamlit/config.toml
```
Excluded on purpose: `.venv`, caches, secrets, large generated files. (`data/rides.csv`, 16 MB, is kept because every part reads it; regenerate any time.)

## Using the dashboard
- **Overview:** six KPI cards (with 4-week change and weekly sparkline), weekly trend vs rain, zone ranking with confidence intervals, four Bengaluru hotspot cards.
- **Explore:** the ETA-drift tipping-point curve, driver x rain interaction charts, deadhead bands, hour x weekday heatmap, cancellation stages, zone map.
- **Predict:** enter a ride at the moment of assignment; get the saved model's calibrated probability, what moves it, and model what-ifs. *Prediction is not causation.*
- **Model & impact:** test-period metrics, ROC, calibration, confusion matrix, importance, and an interactive cost scenario with a transparent calculation and break-even save rate.
- The sidebar filters (date, zone, vehicle, payment) and the **take-rate assumption** apply across Overview and Explore.

## Key assumptions
20% platform take rate is a **project assumption** (the 2025 aggregator guidelines are reported to imply an aggregator share of about 20% at most for own-vehicle drivers; not verified against the primary text or for Uber in Karnataka). The 15% "save rate" for interventions is an **unmeasured assumption**, which is exactly what a switchback A/B test would measure (see `CASE_STUDY.md`).
