# Bailey-Boushay Volunteer Gaps (CSE 163 Final Project)

## Setup

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

All scripts are run from the repository root. Data files are read from
`data/` and plots are saved to `plots/`. The first run of
`nyc_analysis.py` downloads the `all-MiniLM-L6-v2` model (about 90 MB)
from Hugging Face, so it needs an internet connection; later runs use
the cached copy.

## RQ1 and RQ2 (Dante): `volunteer_trends/`

Questions:

- **RQ1:** Which groups (employed and not employed) had the largest drop
  in Washington's formal volunteering rate from 2019 to 2021, and which
  returned to their 2019 rate by 2023? (two-proportion z-tests on
  survey-weighted rates)
- **RQ2:** What times of day and days of the week do people volunteer?
  Does start time (5am-1pm, 2pm-6pm, 7pm-12am) depend on whether they
  are employed (chi-square test of independence), and does each group
  volunteer more on weekdays or weekends (two-proportion z-tests)?

### Data downloads

`data/cev_state_level_summary.csv` (the CEV state-level summary) is
already in the repository. The microdata files below are too large for
the repository and are gitignored, so download them and save them in
`data/` with exactly these names:

1. **CEV microdata** (AmeriCorps). Each year has its own page on
   data.americorps.gov:
   - 2019: https://data.americorps.gov/d/a6ak-yd7k
   - 2021: https://data.americorps.gov/d/n3gv-uwex
   - 2023: https://data.americorps.gov/d/be5g-4c5r

   On each page, open the attachments (under "About" / "Show More") and
   download the "CEV Analytic Data and Setup Files" for that year. Unzip
   it and save the analytic dataset's `.csv` file in `data/` as
   `CEV_2019.csv`, `CEV_2021.csv`, or `CEV_2023.csv`. (The "Export"
   button on these pages downloads only a codebook excerpt, not the
   data.) The code uses only the `state`, `volunteer`, `pemlr`, and
   `supwgt` columns, which are described in the analytic codebook in
   the same download.
2. **ATUS 2025** (Bureau of Labor Statistics):
   https://www.bls.gov/tus/data/datafiles-2025.htm. Under "2025 Basic
   ATUS Data Files," download the Respondent file and the Activity file
   (zip), unzip them, and copy `atusresp_2025.dat` and
   `atusact_2025.dat` into `data/`. Only these two files are needed.

### Files

- `cev_atus_eda.py`: loads and cleans the CEV summary, CEV microdata,
  and ATUS data, and saves `plots/cev_state_trend.png`,
  `plots/cev_state_change.png`, `plots/atus_volunteering_by_period.png`,
  and `plots/atus_volunteering_overall.png` (Figures 1-4 in the report).
- `cev_atus_analysis.py`: runs the RQ1 z-tests (all residents and each
  employment group), the RQ2 chi-square test, and the RQ2 weekday vs.
  weekend z-tests, and prints the results. It also prints a check that
  the weighted rates match the published rates and the smallest
  expected count for the chi-square test.
- `test_cev_atus_eda.py`: tests the loading, cleaning, and plotting
  functions on the small files in `test_data/` (plots go to
  `test_plots/`, so the report's plots are not overwritten).
- `test_cev_atus_analysis.py`: tests the statistical functions on small,
  made-up inputs and `test_data/small_cev_micro.csv`.

### Running

Run every command from the repository root (the folder that contains
`data/`), after the setup and data downloads above:

```bash
python volunteer_trends/cev_atus_eda.py
python volunteer_trends/cev_atus_analysis.py
python volunteer_trends/test_cev_atus_eda.py
python volunteer_trends/test_cev_atus_analysis.py
flake8 volunteer_trends/

## RQ3 and RQ4 (Ian): `nyc_text_analysis/`

Uses `data/nyc_volunteer_opportunities.csv` (NYC Service Volunteer
Opportunities). Questions:

- **RQ3:** How accurately can a sentence transformer (all-MiniLM-L6-v2)
  assign each opportunity description to its category, compared with a
  keyword-matching baseline?
- **RQ4:** What share of descriptions fall below a similarity confidence
  threshold for every category, and what new categories emerge when
  those unmapped descriptions are clustered?

### Files

- `nyc_data.py`: loads the dataset, counts rows with missing data, and
  cleans it (drops missing and duplicate descriptions, adds a combined
  text column).
- `nyc_eda.py`: exploratory data analysis; prints dataset summaries and
  saves `plots/category_counts.png` and `plots/summary_length.png`.
- `nyc_models.py`: the keyword baseline, sentence-transformer
  classifier, evaluation, McNemar's test, threshold sweep, and HDBSCAN
  clustering functions (no main logic).
- `nyc_analysis.py`: runs RQ3 and RQ4 end to end, prints the results,
  and saves `plots/recall_by_category.png`, `plots/threshold_sweep.png`,
  and `plots/cluster_sizes.png`.
- `test_nyc.py`: tests the `nyc_data.py` and `nyc_models.py` functions
  on small hand-checked inputs (does not load the model).
- `test_nyc_eda.py`: tests the data functions and summaries used by
  `nyc_eda.py` on `test_data/small_nyc.csv`.

### Running

```bash
python nyc_text_analysis/nyc_eda.py
python nyc_text_analysis/nyc_analysis.py
python nyc_text_analysis/test_nyc.py
python nyc_text_analysis/test_nyc_eda.py
flake8 nyc_text_analysis/
```
