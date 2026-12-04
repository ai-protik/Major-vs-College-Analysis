"""Cleaning steps for my College Scorecard project (major vs. college).

I put each step in its own function so notebook 01 can run them one by one and I can
check the row counts in between. You can also run the whole thing from the terminal:

    python src/cleaning.py data/raw/Most-Recent-Cohorts-Field-of-Study.csv data/raw/Most-Recent-Cohorts-Institution.csv data/processed

Data: U.S. Department of Education, College Scorecard, October 15, 2026 release.
"""
import os
import sys

import numpy as np
import pandas as pd

# columns I keep from the Field of Study file (one row = one college, one major, one degree level)
FOS_COLUMNS = [
    "UNITID", "OPEID6", "INSTNM", "CONTROL", "MAIN", "CIPCODE", "CIPDESC", "CREDLEV",
    "IPEDSCOUNT2",                  # number of degrees awarded, so program size
    "EARN_MDN_1YR", "EARN_MDN_4YR", "EARN_MDN_5YR", "EARN_MDN_7YR",
    "EARN_COUNT_WNE_4YR",           # grads working and not enrolled
    "EARN_COUNT_NWNE_4YR",          # grads not working and not enrolled
    "EARN_COUNT_HIGH_CRED_4YR",     # grads who went on to a higher degree
    "EARN_MDN_4YR_NAT", "EARN_P25_4YR_NAT", "EARN_P75_4YR_NAT",   # national numbers for the major
    "DEBT_ALL_STGP_EVAL_MDN",
]

# columns I keep from the Institution file (one row = one college)
INSTITUTION_COLUMNS = [
    "UNITID", "STABBR", "REGION", "ADM_RATE", "SAT_AVG", "COSTT4_A", "C150_4",
    "RET_FT4", "PCTPELL", "UGDS", "UGDS_WOMEN",
]

# these columns can have "PS" in them (privacy suppressed) so they need converting later
NUMERIC_FOS_COLUMNS = []
for col in FOS_COLUMNS:
    if col.startswith("EARN_") or col.startswith("DEBT_") or col.startswith("IPEDS"):
        NUMERIC_FOS_COLUMNS.append(col)

BACHELORS_LEVEL = "3"  # CREDLEV code for a bachelor's degree

# names for the 2 digit CIP families (from the CIP 2020 list, I shortened some)
MAJOR_FAMILY_NAMES = {
    "01": "Agriculture", "03": "Natural Resources", "04": "Architecture",
    "05": "Area, Ethnic, and Gender Studies", "09": "Communication and Journalism",
    "10": "Communications Technologies", "11": "Computer Science",
    "12": "Culinary and Personal Services", "13": "Education", "14": "Engineering",
    "15": "Engineering Technologies", "16": "Foreign Languages",
    "19": "Family and Consumer Sciences", "22": "Legal Studies", "23": "English",
    "24": "Liberal Arts and General Studies", "25": "Library Science", "26": "Biology",
    "27": "Mathematics and Statistics", "28": "Military Science",
    "29": "Military Technologies", "30": "Interdisciplinary Studies",
    "31": "Parks, Recreation, and Kinesiology", "34": "Health Related Knowledge",
    "36": "Leisure and Recreation", "38": "Philosophy and Religion", "39": "Theology",
    "40": "Physical Sciences", "41": "Science Technologies", "42": "Psychology",
    "43": "Criminal Justice and Security", "44": "Public Administration and Social Work",
    "45": "Social Sciences", "46": "Construction Trades", "47": "Mechanic and Repair",
    "48": "Precision Production", "49": "Transportation",
    "50": "Visual and Performing Arts", "51": "Health Professions", "52": "Business",
    "54": "History",
}


def load_field_of_study(path):
    """Read the Field of Study csv. Everything is read as text so codes like 0101 keep the zero."""
    return pd.read_csv(path, usecols=FOS_COLUMNS, dtype=str, low_memory=False)


def keep_bachelors(fos):
    """Only keep bachelor's programs."""
    return fos[fos["CREDLEV"] == BACHELORS_LEVEL].copy()


def count_missing_earnings(bachelors):
    """Count programs with no 4 year earnings, split into PS and actually blank."""
    raw = bachelors["EARN_MDN_4YR"]
    return {
        "privacy_suppressed": int((raw == "PS").sum()),
        "blank": int(raw.isna().sum()),
        "reported": int(pd.to_numeric(raw, errors="coerce").notna().sum()),
    }


def to_numbers(fos):
    """Change the earnings and count columns to numbers. PS turns into NaN."""
    fos = fos.copy()
    for col in NUMERIC_FOS_COLUMNS:
        fos[col] = pd.to_numeric(fos[col], errors="coerce")
    fos["MAIN"] = pd.to_numeric(fos["MAIN"], errors="coerce")
    fos["EARN4_REPORTED"] = fos["EARN_MDN_4YR"].notna()
    return fos


def load_institutions(path):
    """Read the Institution file and make the trait columns numeric."""
    inst = pd.read_csv(path, usecols=INSTITUTION_COLUMNS, dtype={"UNITID": str}, low_memory=False)
    for col in INSTITUTION_COLUMNS[3:]:
        inst[col] =pd.to_numeric(inst[col], errors="coerce")
    return inst


def add_college_traits(programs, institutions):
    """Join the college traits onto each program with UNITID (the college ID in both files)."""
    return programs.merge(institutions, on="UNITID", how="left")


def add_major_family(programs):
    """Add the 2 digit CIP code, the family name, and a cleaner major name."""
    programs = programs.copy()
    programs["CIP2"] = programs["CIPCODE"].str[:2]
    programs["FAMILY"] = programs["CIP2"].map(MAJOR_FAMILY_NAMES)
    programs["FAMILY"] = programs["FAMILY"].fillna("Other (CIP " + programs["CIP2"] + ")")
    programs["MAJOR"] = programs["CIPDESC"].str.rstrip(".")
    return programs


def drop_branch_repeats(programs):
    """Keep one row per OPEID6 and major.

    Scorecard works out field of study earnings at the main campus level (OPEID6) and then
    copies the same number onto every branch campus (UNITID) with that major (Field of Study
    documentation, page 1). If I left the copies in, the same graduates would be counted more
    than once, and one copy could be in the training set while another is in the test set.
    When a group has a main campus row (MAIN == 1) I keep that one.
    """
    ordered = programs.sort_values("MAIN", ascending=False)
    deduped = ordered.drop_duplicates(["OPEID6", "CIPCODE"])
    return deduped.sort_values(["OPEID6", "CIPCODE"]).reset_index(drop=True)


def reporting_rate_by_size(bachelors):
    """Percent of programs that report 4 year earnings, grouped by how many degrees they gave."""
    sized = bachelors.dropna(subset=["IPEDSCOUNT2"]).copy()
    bins = [0, 10, 30, 100, np.inf]
    labels = ["10 or fewer", "11 to 30", "31 to 100", "More than 100"]
    sized["size"] = pd.cut(sized["IPEDSCOUNT2"], bins=bins, labels=labels)
    table = sized.groupby("size", observed=True)["EARN4_REPORTED"].agg(["count", "sum"])
    table.columns = ["programs", "reported"]
    table = table.reset_index()
    table["pct_reported"] = 100 * table["reported"] / table["programs"]
    return table


def run_pipeline(fos_path, institution_path, out_dir):
    """Run all the steps, save the cleaned files, and return the counts at each checkpoint."""
    os.makedirs(out_dir, exist_ok=True)
    counts = {}

    fos = load_field_of_study(fos_path)
    counts["field_of_study_rows"] = len(fos)

    bachelors = keep_bachelors(fos)
    counts["bachelors_programs"] = len(bachelors)
    counts.update(count_missing_earnings(bachelors))

    bachelors = to_numbers(bachelors)
    institutions = load_institutions(institution_path)
    counts["institution_rows"] = len(institutions)

    bachelors = add_college_traits(bachelors, institutions)
    bachelors = add_major_family(bachelors)
    bachelors.to_csv(os.path.join(out_dir, "bachelors_all_programs.csv"), index=False)
    reporting_rate_by_size(bachelors).to_csv(os.path.join(out_dir, "reporting_rate_by_size.csv"), index=False)

    with_earnings = bachelors[bachelors["EARN4_REPORTED"]]
    counts["with_earnings"] = len(with_earnings)

    programs = drop_branch_repeats(with_earnings)
    counts["after_dedupe"] = len(programs)
    counts["institutions_opeid6"] = programs["OPEID6"].nunique()
    counts["majors_cip4"] = programs["CIPCODE"].nunique()
    counts["major_families"] = programs["CIP2"].nunique()
    counts["median_earnings"] = float(programs["EARN_MDN_4YR"].median())
    counts["unmatched_to_institution"] = int(programs["STABBR"].isna().sum())
    programs.to_csv(os.path.join(out_dir, "programs.csv"), index=False)
    return counts


if __name__ == "__main__":
    result = run_pipeline(sys.argv[1], sys.argv[2], sys.argv[3])
    for key in result:
        print(key, ":", result[key])
