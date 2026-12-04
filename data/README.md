# Data

## Source

U.S. Department of Education, **College Scorecard**, October 15, 2026 release.

| File | Link |
|---|---|
| Field of Study | https://ed-public-download.scorecard.network/downloads/Most-Recent-Cohorts-Field-of-Study_10152026.zip |
| Institution | https://ed-public-download.scorecard.network/downloads/Most-Recent-Cohorts-Institution_10152026.zip |
| Data page | https://collegescorecard.ed.gov/data/ |
| Data dictionary | https://collegescorecard.ed.gov/data/data-documentation/ |
| Field of Study documentation | https://collegescorecard.ed.gov/files/FieldOfStudyDataDocumentation.pdf |

Use the links that have the date (`_10152026`) in them. When I used the same link without the date it gave me an older 2022 file, and that one doesn’t have the 4 year earnings column.

## Folders

* `raw/` has the two original zip files, the same as I downloaded them. Notebook 01 unzips them into this folder. The unzipped CSVs are about 300 MB, so they are not in the repo.
* `processed/` has the files that `src/cleaning.py` makes (through notebook 01):

| File | Rows | What it is |
|---|---|---|
| `programs.csv` | 24,822 | **The main table.** One bachelor’s program per row (one 4 digit CIP major at one main campus, `OPEID6`) that reports 4 year earnings, with its college traits. |
| `bachelors_all_programs.csv` | 70,944 | Every bachelor’s program, including the ones with no earnings. `EARN4_REPORTED` says which ones report. I use it for the missing data part. |
| `reporting_rate_by_size.csv` | 4 | Percent of programs that report earnings, by how many degrees they gave. |

## Main columns in `programs.csv`

| Column | Meaning |
|---|---|
| `OPEID6` | Main campus ID. Earnings are calculated at this level. |
| `UNITID` | Campus ID, used to join the Institution file |
| `INSTNM` | Institution name |
| `CONTROL` | Public, Private nonprofit, or Private for profit |
| `CIPCODE`, `MAJOR` | 4 digit CIP code and the major name |
| `CIP2`, `FAMILY` | 2 digit CIP code and the major family name |
| `EARN_MDN_4YR` | **Outcome.** Median earnings 4 years after finishing, for federally aided graduates who were working and not enrolled |
| `EARN_MDN_1YR`, `EARN_MDN_5YR`, `EARN_MDN_7YR` | Same thing at 1, 5, and 7 years |
| `EARN_COUNT_WNE_4YR` | How many graduates the 4 year median is based on |
| `EARN_MDN_4YR_NAT`, `EARN_P25_4YR_NAT`, `EARN_P75_4YR_NAT` | National median, 25th, and 75th percentile for that major |
| `EARN_COUNT_HIGH_CRED_4YR` | Graduates who got a higher degree (missing a lot) |
| `IPEDSCOUNT2` | Degrees awarded (program size) |
| `ADM_RATE` | Admission rate |
| `COSTT4_A` | Average cost of attendance |
| `C150_4` | Graduation rate within 6 years |
| `RET_FT4` | Full time retention rate |
| `PCTPELL` | Share of undergrads with Pell grants |
| `UGDS` | Undergraduate enrollment |
| `UGDS_WOMEN` | Share of undergrads who are women |
| `REGION`, `STABBR` | Region code and state |
