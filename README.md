# Hospital Length of Stay and Bed Capacity Optimization

**Author:** Krishn Patel  
**Program:** M.Sc. Mathematics, 2025 to 2027  
**Affiliation:** Department of Mathematics, IIT Bombay

## Overview

This consulting style portfolio project supports a hospital operations leadership engagement. Leadership needs a clear view of length of stay, midnight occupancy, delayed discharges, weekend flow, and seasonal flu surge, then a feasible bed and staffing plan. The work uses synthetic admissions, unit capacity, and daily operations extracts only. No real patient identifiers are present.

The workflow forecasts length of stay and unit occupancy, ranks bottleneck units, quantifies boarding and overflow cost, and solves a linear program for staffed beds, surge beds, overtime nursing hours, and weekend discharge teams. The close is a 90 day operations roadmap.

## Business questions

1. Which units and seasons create occupancy pressure and boarding cost?
2. How large are weekend discharge gaps, delayed discharge bed days, and flu occupancy lifts?
3. Can admission time features forecast length of stay, and can lag features forecast next day census?
4. Which units are bottlenecks once occupancy, overflow, and boarding cost are combined?
5. What staffed bed, surge, overtime, and weekend discharge plan covers a 14 day peak window at lower incremental cost?

## Data

Synthetic data live under `data/raw/` and are created by `data/raw/generate_data.py` with a fixed seed of 42.

* `admissions_discharges.csv`: encounter stays with unit, acuity, weekday, flu flag, delay days, weekend holds, and boarding days
* `unit_capacity_staffing.csv`: licensed beds, staffed beds, surge beds, nurse ratios, wage rates, and congestion cost rates
* `daily_unit_operations.csv`: daily census, occupancy, discharges, overflow, boarding hours, and congestion cost by unit

Processed feature tables, bottleneck scores, and train or holdout splits are written to `data/processed/`.

Portfolio facts from the seeded run:

* 17,795 encounters across 5 units and 549 operating days from July 2024 through December 2025
* Mean length of stay 5.22 days and mean staffed occupancy 82.6 percent
* Delayed discharges on 19.1 percent of completed stays
* Flu season months included on purpose, with weekend discharge friction and boarding when units hit hard capacity

## Repository layout

```
hospital_bed_capacity/
  data/raw/
  data/processed/
  notebooks/
  src/
  outputs/figures/
  requirements.txt
  LICENSE
  README.md
```

## Notebooks

1. `01_exploratory_data_analysis.ipynb`: occupancy timeline, LOS mix, weekend discharges, flu pressure, delay patterns
2. `02_data_preprocessing_and_feature_engineering.ipynb`: leakage safe encounter features, occupancy lags, chronological split
3. `03_model_training_and_evaluation.ipynb`: LOS and occupancy forecasts with MAE, RMSE, MAPE, and R2
4. `04_optimization_and_statistical_analysis.ipynb`: weekend and flu tests plus bed and staffing capacity optimization
5. `05_business_insights_and_recommendations.ipynb`: bottleneck narrative, boarding cost, and 90 day operations roadmap

## Setup

```bash
cd hospital_bed_capacity
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduce results

```bash
python3 data/raw/generate_data.py
python3 -m src.run_pipeline
```

The pipeline writes:

* `outputs/metrics.json`
* forecast and staffing artifacts under `outputs/`
* figures under `outputs/figures/`
* processed tables under `data/processed/`

Open the notebooks in order after the pipeline has run, or execute each notebook top to bottom from the project root so `src` imports resolve.

## Method summary

* Encounter table for length of stay, with delay and weekend hold fields reserved for operations diagnosis
* Daily unit panel for occupancy, with lag census, lag flow, weekday, and flu season features
* Length of stay models: mean baseline, Ridge, Random Forest, and Gradient Boosting on a chronological 90 day holdout
* Occupancy models: seasonal naive, persist lag, Ridge, Random Forest, and Gradient Boosting
* Statistical checks: Mann Whitney tests for weekend discharges, flu occupancy, and delayed stay length
* Bottleneck score: weighted mix of mean occupancy, high occupancy days, boarding cost, and congestion cost
* Capacity layer: PuLP linear program for staffed beds, surge beds, overtime hours, uncovered peak, and weekend discharge teams
* Planning demand: 90th percentile of the occupancy forecast over the last 14 days of the study window

## Key results (seed 42)

* Gradient Boosting occupancy forecast: MAE 2.55 beds, RMSE 3.27, MAPE 8.67 percent, R2 0.965
* Seasonal naive occupancy MAE 6.14 beds; persist lag MAE 2.84 beds
* Gradient Boosting length of stay forecast: MAE 1.64 days versus mean baseline MAE 1.80 days
* ICU is the bottleneck unit, with mean staffed occupancy 85.9 percent and flu occupancy 99.8 percent
* Weekend unit discharges average 4.02 versus 7.37 on weekdays; Sunday occupancy is 8.3 points above Tuesday
* Flu season occupancy averages 95.1 percent versus 79.0 percent outside flu months
* Delayed discharges run 1.93 days longer and consume 6,196 delay bed days
* Observed boarding cost is 585,910 dollars; overflow cost is 1,465,140 dollars; combined congestion cost is 3,564,004 dollars
* Peak boarding month is February 2025 at 137,236 dollars
* The capacity plan staffs 15 additional licensed beds, opens 5 surge beds, adds 95.9 overtime hours and 2 weekend discharge teams
* Planning window incremental cost falls from 26,686 dollars to 20,063 dollars, a 24.8 percent reduction

## 90 day operations roadmap

Days 1 to 30: stand up a daily occupancy huddle, publish unit boarding hours, and track Friday ready patients who remain through Sunday. Build a delay reason code for post acute placement, transport, and family pickup.

Days 31 to 60: staff ICU, Telemetry, MedSurg, and Surgical licensed beds to the linear program, open surge only after licensed beds are staffed, and roster two weekend discharge teams. Pair nurse overtime with the planning census rather than a flat weekend roster.

Days 61 to 90: lock a flu surge playbook with occupancy triggers at 90 and 95 percent, review delay bed days weekly, and freeze KPIs for length of stay, Sunday occupancy, boarding hours, and overflow cost.

## Data realism and interview talking points

Synthetic hospital data is appropriate here because real admission tapes, staffing rosters, and boarding logs are confidential and often impossible to publish in a portfolio. The generator still encodes the structure interviewers care about: unit specific length of stay, acuity mix, weekend discharge friction, delayed discharges, flu season lifts, overflow into surge beds, and boarding when hard capacity binds.

The methodology transfers to a real hospital extract with limited redesign. Replace the three CSVs with warehouse tables for encounters, unit capacity, and daily census. Keep the same leakage rule for admission time length of stay features, the same chronological holdout, the same occupancy lag model, and the same capacity linear program. What changes in production is governance: bed board rules, union staffing constraints, and clinical escalation paths, not the core math.

Interview angles you can defend:

* Why occupancy is easier to forecast than length of stay: census is persistent, while admission time features miss later discharge delays
* Why delay fields stay out of the length of stay model: they are known after the stay starts and would leak the operational outcome
* Why weekend effects show up as Sunday occupancy and boarding, not only as a Monday census spike
* Why the linear program staffs licensed beds before paying overflow rates: flex bed cost is lower than surge overflow cost
* Why ICU ranks as the bottleneck even when MedSurg has more beds: flu occupancy, high occupancy days, and boarding cost concentrate there

## Resume Pointers (LaTeX Ready)

* Forecasted daily unit occupancy across 17795 synthetic encounters, reaching holdout MAE 2.55 beds and R2 0.965.
* Built a gradient boosting occupancy forecast that beat seasonal naive MAE of 6.14 beds on a 90 day holdout.
* Quantified 585910 dollars of boarding cost and named ICU as the bottleneck unit at 85.9 percent occupancy.
* Optimized bed and staffing capacity with a PuLP linear program, cutting planning window cost by 24.8 percent.
* Showed delayed discharges add 1.93 LOS days and 6196 bed days, then delivered a 90 day operations roadmap.

## License

MIT License. Copyright (c) 2026 Krishn Patel.
