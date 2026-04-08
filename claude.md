# CLAUDE.md

This file provides project context and working conventions for Claude or any AI coding assistant operating in this repository.

## Project Summary

This repository contains a **Streamlit-based DOE (Design of Experiments) application** for airtightness / leak-test parameter development.

Primary goals:
- Generate randomized DOE experiment tables for airtightness testing
- Calculate response variables from completed experiment data
- Select optimal parameter combinations using practical engineering filters
- Simulate pass/fail threshold rules and quantify false-pass / false-reject risk
- Perform basic statistical analysis and generate CCD axial points for second-order follow-up experiments

UI language and user-facing content are primarily **Traditional Chinese**.

## Tech Stack

- Python
- Streamlit
- pandas
- NumPy
- Plotly
- SciPy
- statsmodels
- openpyxl
- XlsxWriter

## Entry Point

- Main app: `app.py`

Run locally with:

```bash
python -m streamlit run app.py
```

## High-Level Architecture

The app is a single-page Streamlit application organized into five functional tabs:

1. **模組一：DOE 表格產生器**
2. **模組二：響應變數計算**
3. **模組三：參數優選決策**
4. **模組四：界線判定**
5. **模組五：基礎統計分析**

`app.py` is responsible for:
- Streamlit page setup
- global CSS styling
- `st.session_state` initialization
- tab layout
- importing and rendering each module

## Repository Structure

```text
app.py
README.md
requirements.txt
.streamlit/config.toml
modules/
  doe_generator.py
  response_calc.py
  param_selector.py
  threshold.py
  stats_analysis.py
  threshold.py
utils/
  excel_export.py
scripts/
  generate_sample_data.py
sample_data/
```

## Module Responsibilities

### `modules/doe_generator.py`
Responsibilities:
- Generate a `2^4` full-factorial DOE matrix
- Add configurable center points
- Randomize run order
- Build a 12-step measurement sequence using the three-anchor method
- Generate CCD axial points (`CCC` or `CCF`)
- Merge axial points back into an existing DOE table

Important functions:
- `generate_doe_matrix()`
- `randomize_run_order()`
- `build_measurement_sequence()`
- `generate_axial_points()`
- `merge_doe_with_axial()`
- `render_doe_generator()`

Key factor columns:
- `Pvac`
- `Tvac`
- `Tstab`
- `Ttest`

### `modules/response_calc.py`
Responsibilities:
- Load completed DOE Excel files
- Validate required columns
- Define OK / NG sample groups
- Calculate response variables
- Export full and Minitab-friendly result tables

Core response definitions:
- `Y1_TotalTime` = `Tvac + Tstab + Ttest`
- `Y2_AUC` = discrimination quality between OK and NG samples
- `Y3_GapQ` = safety margin between OK and NG distributions
- `Y4_Stability` = range of golden-sample anchor measurements (`Step1/6/12`)

Important functions:
- `calc_y1()`
- `calc_y4()`
- `calc_auc_score()`
- `calc_gap_q()`
- `extract_all_sample_ids()`
- `render_response_calc()`

### `modules/param_selector.py`
Responsibilities:
- Filter experimental runs using a four-stage engineering decision flow
- Recommend a best parameter set

Filtering stages:
1. AUC lower bound
2. Y4 upper bound
3. GapQ lower bound
4. Final sort preference: throughput-first or safety-first

Outputs saved into session state:
- `best_param_row`
- `filtered_df`

### `modules/threshold.py`
Responsibilities:
- Let the user choose a candidate parameter set
- Simulate a decision threshold `t`
- Compute confusion matrix metrics
- Visualize risk of false negatives and false positives

Critical business meaning:
- **False Negative (FN)** = bad part passed as good part
- This is treated as the most severe failure mode in the UI and logic

Important functions:
- `calc_confusion_matrix()`
- `render_threshold_determination()`

### `modules/stats_analysis.py`
Responsibilities:
- Fit first-order / interaction / partial quadratic regression models
- Produce ANOVA tables
- Display Pareto-style standardized effect charts
- Run curvature tests comparing Corner vs Center points
- Recommend factors for CCD follow-up
- Generate and merge CCD axial-point tables

Important helpers:
- `_run_curvature_test()`
- `_detect_quadratic_factors()`
- `_build_formula()`
- `_extract_main_effect_pvalues()`
- `_extract_factor_bounds()`
- `_infer_measurement_setup()`
- `_select_base_experiment_df()`
- `render_stats_analysis()`

### `utils/excel_export.py`
Responsibilities:
- Export DataFrames as formatted Excel files
- Apply header styling, cell highlighting, column width adjustment, and frozen panes

Important function:
- `export_formatted_xlsx()`

### `scripts/generate_sample_data.py`
Responsibilities:
- Generate a realistic filled sample DOE workbook for local testing/demo
- Simulate OK/NG sample behavior and noise patterns

Use this when you need reproducible demo data without manual Excel editing.

## Core Experimental Concepts

### Three-anchor measurement design

Each DOE row contains a 12-step measurement sequence:
- `Step1`, `Step6`, `Step12` are fixed to the golden sample
- remaining steps are assigned to the other 9 samples in randomized order

This is used to monitor drift / stability during the measurement cycle.

### Sample grouping model

Typical workflow assumes:
- 10 total sample IDs
- 1 golden sample
- 5 OK samples
- 5 NG samples

The UI expects the engineer to assign OK/NG labels in Module 2.

### NG direction

Some analyses depend on whether NG parts are expected to have:
- higher dP than OK parts, or
- lower dP than OK parts

This affects:
- AUC calculation
- GapQ calculation
- threshold rule interpretation in Module 4

## Session State Contract

The app relies heavily on `st.session_state`. These keys are important:

- `doe_df`
- `raw_df`
- `result_df`
- `best_param_row`
- `filtered_df`
- `ok_ids`
- `ng_ids`
- `ng_direction`
- `axial_df`
- `merged_doe_df`
- `ccd_selected_factors`
- `ccd_design_type`

When changing module behavior, preserve this contract unless intentionally refactoring all dependent modules.

## Data / Column Conventions

The application assumes consistent DOE sheet columns.

Core structure:
- `Run_Order`
- `Std_Order`
- `Point_Type`
- `Pvac`
- `Tvac`
- `Tstab`
- `Ttest`
- `Step1_ID ... Step12_ID`
- `Step1_dP ... Step12_dP`

Calculated result columns:
- `Y1_TotalTime`
- `Y2_AUC`
- `Y3_GapQ`
- `Y4_Stability`

Do not rename these lightly; multiple modules depend on exact column names.

## Development Conventions

### Language and UX
- Keep end-user UI text in **Traditional Chinese**
- Keep code identifiers in English where already established
- Preserve engineering wording around OK/NG, AUC, GapQ, Y4, CCD, Corner, Center, Axial

### Code style
- Match the existing style: straightforward functional modules, minimal abstraction
- Prefer small helper functions when logic is reused or domain-specific
- Add docstrings for non-trivial functions
- Avoid introducing unnecessary framework complexity

### Dependency rules
- Keep dependencies lightweight and compatible with Streamlit Community Cloud
- Prefer using existing libraries already listed in `requirements.txt`
- Avoid adding system-level dependencies unless absolutely necessary

### UI implementation guidance
- Favor Streamlit primitives already used in the project
- Maintain the current visual style and metric-card-heavy layout
- Use Plotly for interactive charts
- Preserve download/export workflows when changing data pipelines

## Known Behavioral Assumptions

- Module 2 expects an `.xlsx` generated from Module 1 or an equivalent sheet with identical schema
- Module 3 depends on Module 2 having already computed the response columns
- Module 4 depends on both Module 2 and Module 3 state being present
- Module 5 depends on Module 2 results and may optionally use Module 1/raw DOE data for CCD follow-up
- CCD merge logic preserves existing `Run_Order` values and only assigns new run order numbers to added axial points

## Common Tasks for an AI Assistant

When working in this repo, common useful tasks include:

1. Fixing validation or edge-case bugs in the DOE workflow
2. Improving statistical output clarity without breaking current calculations
3. Enhancing Streamlit UI/UX while preserving the engineering workflow
4. Extending Excel export formatting
5. Adding safeguards around session-state dependencies
6. Improving sample-data generation for demos/testing

## Safe Change Strategy

Before editing, check impact on:
- downstream session-state usage
- exact Excel column names
- Minitab export format
- NG direction logic
- Corner / Center / Axial point handling

For any non-trivial change:
- inspect all five modules
- verify whether exported files still match expected schema
- ensure Streamlit tabs still work in sequence

## Suggested Validation After Changes

After code changes, validate at least these flows:

1. Launch app successfully:

```bash
python -m streamlit run app.py
```

2. Module 1 can generate and download a DOE file
3. Module 2 can ingest a valid filled workbook and compute all four responses
4. Module 3 can filter and recommend a best row
5. Module 4 can display threshold metrics and confusion matrix
6. Module 5 can fit a model and, if selected, generate CCD axial-point output

Optional demo-data workflow:

```bash
python scripts/generate_sample_data.py
```

Then upload `sample_data/DOE_TestData_Filled.xlsx` into the app.

## Notes for Future Refactors

- If refactoring repeated DOE logic, consider carefully whether shared helpers should move into a common domain module.
- If adding tests, prioritize pure functions first:
  - DOE generation
  - AUC / GapQ calculations
  - confusion-matrix logic
  - curvature-test helpers
- If adding new result metrics, ensure Module 2 export, Module 3 filtering, and Module 5 analysis remain coherent.
