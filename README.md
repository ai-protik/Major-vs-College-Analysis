# Does Your Major Matter More Than Your College?

This repo has the data and analysis code for my DS 201 final project (Principles of Data Science, Fall 2026, Lafayette College).

**Author:** A I Sufian Murad Protik
**Web app:** https://major-vs-college.streamlit.app/ 
**Analysis:** https://github.com/ai-protik/Major-vs-College-Analysis

## The question

How much of the variation in early career earnings across U.S. bachelor’s programs goes with a student’s **major**, and how much goes with the **traits of their college** (admission rate, cost, graduation and retention rates, Pell share, enrollment, share of women, and public or private)?

## Main results

| Finding | Number |
|---|---|
| Variation explained on unseen colleges, major family only | 51% |
| Same thing, college traits only | 14% |
| Same thing, both together | 62% |
| What college traits add on top of major | +10 points |
| Fields where college traits add the most | Computer science (+48), business (+39) |
| Fields where they add the least | Visual and performing arts (+17), engineering (+21), foreign languages (+23) |
| History, psychology, English | +42, +42, +38, but these use only one or two detailed majors, so the college traits do all the work there |
| Private nonprofit vs. public, no controls | 5% more |
| Private nonprofit vs. public, same major family and similar college traits | 7% less |
| Classifying above vs. below median earnings | 82% accuracy (guessing gets 50%) |
| 7 years after finishing | Major still explains much more, college traits go up a little |

None of this is causal. These are relationships in the data.

## Repository structure

```
├── README.md                     this file
├── requirements.txt              packages you need
├── data/
│   ├── README.md                 where the data came from, links, column dictionary
│   ├── raw/                      the original College Scorecard files (zipped)
│   └── processed/                cleaned files that notebook 01 makes
├── src/
│   ├── cleaning.py               DATA CLEANING, each step is a function
│   └── analysis.py               MODELING, all the models and tests
└── notebooks/                    run them in order, they are already run with outputs saved
    ├── 01_data_cleaning.ipynb             raw files → programs.csv, with counts at each step
    ├── 02_exploratory_analysis.ipynb      EDA charts and SQL queries (SQLite)
    ├── 03_public_vs_private.ipynb         Mann Whitney U test and OLS with controls
    ├── 04_major_vs_college_models.ipynb   the three regression models, fields, 4 vs. 7 years
    ├── 05_classification.ipynb            logistic regression and decision tree
    └── 06_missing_data_and_lafayette.ipynb  who is missing from the data, Lafayette case study
```

**Where things are**

| Looking for | File |
|---|---|
| Data cleaning code | `src/cleaning.py`, and notebook 01 walks through it |
| Raw data | `data/raw/` |
| Cleaned data that everything else uses | `data/processed/programs.csv` |
| Visualizations | notebooks 02 to 06 (the charts are saved in the outputs) |
| SQL queries | `notebooks/02_exploratory_analysis.ipynb` |
| Statistical tests | `notebooks/03_public_vs_private.ipynb` |
| Regression models and evaluation | `src/analysis.py`, `notebooks/04_major_vs_college_models.ipynb` |
| Classification models and evaluation | `src/analysis.py`, `notebooks/05_classification.ipynb` |

## Data

U.S. Department of Education, **College Scorecard**, October 15, 2026 release. The links and the column dictionary are in [`data/README.md`](data/README.md).

How the rows go down through cleaning (notebook 01 checks these with `assert`):

| Step | Programs |
|---|---|
| Field of Study file, all degree levels | 223,587 rows |
| Bachelor’s only (`CREDLEV == 3`) | 70,944 |
| With 4 year earnings reported | 27,063 (43,881 missing: 42,955 privacy suppressed and 926 blank) |
| One row per main campus (`OPEID6`) and major | **24,822** at 1,746 institutions |
| With every college trait (what the models use) | 23,060 at 1,385 institutions |

The step with `OPEID6` is there because branch campuses repeat their main campus’s earnings for the same major. If I kept those, the same graduates would be counted twice, and a copy could be in the training set while another copy is in the test set.

## Methods

* **Outcome:** log of median earnings 4 years after finishing.
* **Train/test split:** 80/20 **by institution** (`GroupShuffleSplit` on `OPEID6`), so the models are always tested on colleges they never saw. I repeated it with 5 seeds to see how much the numbers move.
* **Regression:** linear regression with major family only, college traits only, and both. Scored with held out R² and RMSE.
* **By field:** inside engineering, business, computer science, visual and performing arts, English, history, foreign languages, and psychology, the detailed major alone vs. the detailed major plus college traits.
* **Inference:** Mann Whitney U test (computer science, public vs. private nonprofit), and OLS with standard errors clustered by institution.
* **Classification:** logistic regression and a decision tree for above vs. below median earnings, with accuracy, confusion matrices, and feature importance.

## How to run

```bash
pip install -r requirements.txt
cd notebooks
jupyter notebook
```

Run notebook 01 first. It unzips the raw files and writes everything in `data/processed`.

You can also do it from the terminal (unzip `data/raw` first):

```bash
python src/cleaning.py data/raw/Most-Recent-Cohorts-Field-of-Study.csv data/raw/Most-Recent-Cohorts-Institution.csv data/processed
python src/analysis.py data/processed/programs.csv
```

The seeds are fixed (201 for the main split, then 1 to 4), so you should get the same numbers.

## Limitations

* Earnings only cover graduates who got **federal aid** and were **working and not in school** that year.
* 61.9% of bachelor’s programs don’t report earnings, mostly the small ones, so small colleges and rare majors are underrepresented.
* People in grad school are left out, which matters for majors like biology and psychology.
* Students pick their colleges and majors, so nothing here is causal.

## References

* Dale, S. B., & Krueger, A. B. (2002). Estimating the payoff to attending a more selective college: An application of selection on observables and unobservables. *The Quarterly Journal of Economics, 117*(4), 1491 to 1527.
* Eide, E. R., Hilmer, M. J., & Showalter, M. H. (2016). Is it where you go or what you study? The relative influence of college selectivity and college major on earnings. *Contemporary Economic Policy, 34*(1), 37 to 46.
* U.S. Department of Education. (2026). *College Scorecard data* [Data set]. https://collegescorecard.ed.gov/data/
