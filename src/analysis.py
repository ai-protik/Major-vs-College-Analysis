"""Models and tests for the major vs. college project.

Both the notebooks and the Streamlit app import this file, so all the numbers come from the
same code.

Outcome: log of median earnings 4 years after finishing the degree (EARN_MDN_4YR).
One row = one bachelor's program, so one 4 digit CIP major at one institution (OPEID6).
Every train/test split is done by institution (OPEID6), which means a model is always
tested on colleges it did not see when training.
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

MAIN_SEED = 201                  # seed for the main 80/20 split
ALL_SEEDS = [201, 1, 2, 3, 4]    # main seed plus 4 more, to see how much the results move

# college traits that go in the models, with readable names for charts
COLLEGE_TRAITS = {
    "ADM_RATE": "Admission rate",
    "COSTT4_A": "Cost of attendance",
    "C150_4": "Graduation rate",
    "RET_FT4": "Retention rate",
    "PCTPELL": "Share of students with Pell grants",
    "LOG_UGDS": "Undergraduate enrollment (log)",
    "UGDS_WOMEN": "Share of undergrads who are women",
}
CONTROL_TYPES = ["Public", "Private, nonprofit", "Private, for-profit"]
MODEL_NAMES = ["Major only", "College only", "Both"]

# fields for the "does it depend on the field" part
FIELDS_TO_COMPARE = {"14": "Engineering", "52": "Business", "11": "Computer Science",
                     "50": "Visual and Performing Arts", "23": "English",
                     "54": "History", "16": "Foreign Languages", "42": "Psychology"}


# loading the data

def load_programs(path):
    """Read programs.csv and add the log columns."""
    programs = pd.read_csv(path, low_memory=False,
                           dtype={"UNITID": str, "OPEID6": str, "CIPCODE": str, "CIP2": str})
    programs["LOG_EARN"] = np.log(programs["EARN_MDN_4YR"])
    programs["LOG_EARN_7YR"] = np.log(programs["EARN_MDN_7YR"])
    programs["LOG_UGDS"] = np.log(programs["UGDS"].where(programs["UGDS"] > 0))
    return programs


def model_rows(programs):
    """Only programs that have every college trait, so all the models use the same rows."""
    needed = list(COLLEGE_TRAITS) + ["CONTROL", "CIP2", "LOG_EARN"]
    usable = programs[programs["CONTROL"].isin(CONTROL_TYPES)]
    return usable.dropna(subset=needed).copy()


def split_by_institution(rows, seed=MAIN_SEED, test_size=0.2):
    """80/20 split where all programs from the same institution go on the same side."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(rows, groups=rows["OPEID6"]))
    return rows.iloc[train_idx], rows.iloc[test_idx]


# building the model inputs

def build_features(rows, use_major, use_college, major_col="CIP2", columns=None):
    """Make the X table for a model.

    use_major: one 0/1 column for each major (family or detailed major)
    use_college: the college traits plus 0/1 columns for public/private
    columns: for the test set, so it has the same columns as the training set
    """
    parts = []
    if use_major:
        parts.append(pd.get_dummies(rows[major_col], prefix="major", dtype=float))
    if use_college:
        parts.append(rows[list(COLLEGE_TRAITS)].astype(float))
        parts.append(pd.get_dummies(rows["CONTROL"], prefix="control", dtype=float))
    features = pd.concat(parts, axis=1)
    if columns is not None:
        # a test college might not have every major, so fill missing columns with 0
        features = features.reindex(columns=columns, fill_value=0.0)
    return features


def fit_and_score(train, test, use_major, use_college, major_col="CIP2", target="LOG_EARN"):
    """Fit linear regression on train, then return R^2 and RMSE (in dollars) on test."""
    x_train = build_features(train, use_major, use_college, major_col)
    x_test = build_features(test, use_major, use_college, major_col, columns=x_train.columns)
    scaler = StandardScaler().fit(x_train)
    model = LinearRegression().fit(scaler.transform(x_train), train[target])
    predicted = model.predict(scaler.transform(x_test))
    r2 = r2_score(test[target], predicted)
    # go back from log to dollars before taking the error
    rmse_dollars = float(np.sqrt(mean_squared_error(np.exp(test[target]), np.exp(predicted))))
    return r2, rmse_dollars


# the analyses

def compare_three_models(rows, seeds=ALL_SEEDS, target="LOG_EARN"):
    """R^2 and RMSE for major only, college only, and both, on every split."""
    results = []
    models = [("Major only", True, False), ("College only", False, True), ("Both", True, True)]
    for seed in seeds:
        train, test = split_by_institution(rows, seed=seed)
        for name, use_major, use_college in models:
            r2, rmse = fit_and_score(train, test, use_major, use_college, target=target)
            results.append({"seed": seed, "model": name, "r2": r2, "rmse": rmse})
    return pd.DataFrame(results)


def compare_within_fields(rows, fields=FIELDS_TO_COMPARE, seeds=ALL_SEEDS):
    """Inside one field: detailed major only vs. detailed major plus college traits."""
    results = []
    for code, name in fields.items():
        field_rows = rows[rows["CIP2"] == code]
        major_only = []
        with_college = []
        for seed in seeds:
            train, test = split_by_institution(field_rows, seed=seed)
            major_only.append(fit_and_score(train, test, True, False, major_col="CIPCODE")[0])
            with_college.append(fit_and_score(train, test, True, True, major_col="CIPCODE")[0])
        gains = np.array(with_college) - np.array(major_only)
        results.append({"CIP2": code, "field": name, "programs": len(field_rows),
                        "colleges": field_rows["OPEID6"].nunique(),
                        "r2_major_only": np.mean(major_only), "r2_with_college": np.mean(with_college),
                        "gain": gains.mean(), "gain_min": gains.min(), "gain_max": gains.max()})
    return pd.DataFrame(results)


def public_vs_private(rows, cip_code="1107"):
    """Public vs. private nonprofit, done two ways.

    1. Mann Whitney U test inside one major (computer science by default, each college shows
       up once there). It does not assume the earnings are normal.
    2. OLS of log earnings on a private nonprofit dummy, adding controls one step at a time.
       The standard errors are clustered by institution since programs at the same college
       are not independent of each other.
    """
    one_major = rows[(rows["CIPCODE"] == cip_code) & rows["CONTROL"].isin(["Public", "Private, nonprofit"])]
    public = one_major.loc[one_major["CONTROL"] == "Public", "EARN_MDN_4YR"]
    private = one_major.loc[one_major["CONTROL"] == "Private, nonprofit", "EARN_MDN_4YR"]
    test = stats.mannwhitneyu(public, private, alternative="two-sided")
    mann_whitney = {"major": one_major["MAJOR"].iloc[0], "n_public": len(public),
                    "n_private": len(private), "median_public": float(public.median()),
                    "median_private": float(private.median()), "p_value": float(test.pvalue)}

    both_types = rows[rows["CONTROL"].isin(["Public", "Private, nonprofit"])].copy()
    both_types["PRIVATE"] = (both_types["CONTROL"] == "Private, nonprofit").astype(int)
    # standardize the traits (z scores) so the coefficients are on the same scale
    for trait in COLLEGE_TRAITS:
        both_types[trait + "_z"] = (both_types[trait] - both_types[trait].mean()) / both_types[trait].std()
    trait_terms = " + ".join([trait + "_z" for trait in COLLEGE_TRAITS])
    formulas = {
        "No controls": "LOG_EARN ~ PRIVATE",
        "Plus major family": "LOG_EARN ~ PRIVATE + C(CIP2)",
        "Plus major family and college traits": "LOG_EARN ~ PRIVATE + C(CIP2) + " + trait_terms,
    }
    ols_rows = []
    for name, formula in formulas.items():
        fit = smf.ols(formula, data=both_types).fit(cov_type="cluster",
                                                     cov_kwds={"groups": both_types["OPEID6"]})
        coef = fit.params["PRIVATE"]
        low, high = fit.conf_int().loc["PRIVATE"]
        # exp(b) - 1 changes a difference in logs into a percent difference
        ols_rows.append({"model": name, "pct_difference": 100 * (np.exp(coef) - 1),
                         "ci_low": 100 * (np.exp(low) - 1), "ci_high": 100 * (np.exp(high) - 1),
                         "p_value": float(fit.pvalues["PRIVATE"]), "n": int(fit.nobs)})
    return mann_whitney, pd.DataFrame(ols_rows)


def classify_high_earners(rows, seed=MAIN_SEED):
    """Predict if a program earns more than the median of the model rows."""
    median = rows["EARN_MDN_4YR"].median()
    above = (rows["EARN_MDN_4YR"] > median).astype(int)
    train, test = split_by_institution(rows, seed=seed)
    x_train = build_features(train, True, True)
    x_test = build_features(test, True, True, columns=x_train.columns)
    y_train = above.loc[train.index]
    y_test = above.loc[test.index]

    scaler = StandardScaler().fit(x_train)
    logistic = LogisticRegression(max_iter=2000).fit(scaler.transform(x_train), y_train)
    logistic_pred = logistic.predict(scaler.transform(x_test))

    tree = DecisionTreeClassifier(max_depth=5, min_samples_leaf=50, random_state=seed)
    tree.fit(x_train, y_train)
    tree_pred = tree.predict(x_test)

    # add up the importances so all the major dummies count as one thing, same for public/private
    importance = pd.Series(tree.feature_importances_, index=x_train.columns)
    grouped = {}
    grouped["Major family (all categories)"] = importance[importance.index.str.startswith("major_")].sum()
    for trait, label in COLLEGE_TRAITS.items():
        grouped[label] = importance[trait]
    grouped["Public or private"] = importance[importance.index.str.startswith("control_")].sum()

    return {
        "median": float(median),
        "baseline_accuracy": float(max(y_test.mean(), 1 - y_test.mean())),
        "logistic_accuracy": accuracy_score(y_test, logistic_pred),
        "logistic_confusion": confusion_matrix(y_test, logistic_pred),
        "tree_accuracy": accuracy_score(y_test, tree_pred),
        "tree_confusion": confusion_matrix(y_test,tree_pred),
        "tree_importance": pd.Series(grouped).sort_values(ascending=False),
    }


def four_vs_seven_years(rows, seeds=ALL_SEEDS):
    """Redo the three model comparison on programs that have both 4 and 7 year earnings."""
    both = rows.dropna(subset=["LOG_EARN_7YR"])
    four = compare_three_models(both, seeds, target="LOG_EARN")
    four["outcome"] = "4 years"
    seven = compare_three_models(both, seeds, target="LOG_EARN_7YR")
    seven["outcome"] = "7 years"
    return pd.concat([four, seven], ignore_index=True), len(both)


def summarize(results):
    """Mean, lowest, and highest R^2 for each model (and each outcome if there is one)."""
    if "outcome" in results.columns:
        keys = ["outcome", "model"]
    else:
        keys = ["model"]
    return results.groupby(keys)["r2"].agg(["mean", "min", "max"]).rename(
        columns={"min": "low", "max": "high"}).reset_index()


if __name__ == "__main__":
    # quick check from the terminal: python src/analysis.py data/processed/programs.csv
    import sys
    data = model_rows(load_programs(sys.argv[1]))
    print("model rows:", len(data), " institutions:", data["OPEID6"].nunique())
    three = compare_three_models(data)
    print(three[three["seed"] == MAIN_SEED].round(3))
    print(summarize(three).round(3))
    print(compare_within_fields(data).round(3))
    mw, ols = public_vs_private(data)
    print(mw)
    print(ols.round(3))
    clf = classify_high_earners(data)
    print(clf["logistic_accuracy"], clf["tree_accuracy"], clf["baseline_accuracy"])
    print(clf["tree_importance"].round(3))
    seven, n_both = four_vs_seven_years(data)
    print("programs with 4 and 7 year earnings:", n_both)
    print(summarize(seven).round(3))
