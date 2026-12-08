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

<!-- TODO (Dante): describe your files and run commands here. -->

_Placeholder: Dante's section goes here._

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
