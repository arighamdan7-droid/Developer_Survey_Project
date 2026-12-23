# Data Analysis Studio

A Streamlit application for interactive analysis of uploaded CSV and Excel (.xlsx) datasets. The Stack Overflow Developer Survey 2026 student workbook is the main case study, but its special cleaning rules and questions appear only for compatible survey columns.

## Run locally (Windows PowerShell)

From the project directory:

```powershell
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

If the environment and packages are already installed, activate it and run the last command only. Use Python 3.11 or newer (compatible dependency versions are listed in requirements.txt).

## Application workflow

1. Upload a CSV or XLSX in the sidebar. For Excel, select the correct worksheet (Student Dataset for the provided survey). CSV separator and encoding can be selected.
2. Dashboard: review dimensions, missing cells, excess duplicate rows and completeness for raw or working data.
3. Data Explorer: examine first/last rows, stored types, suggested roles and summary statistics.
4. Data Cleaning: review missing values, select a treatment, inspect duplicate groups, standardize text, convert types with preview, and detect potential outliers using IQR. Review history and reset if needed.
5. EDA: select numerical summaries, frequency distributions, group-by aggregation, correlations and cross-tabulations. Use the interactive filters to narrow the data. For the survey, the Survey Questions tab contains the 22 analysis questions.
6. Visualization: choose from histogram, bar, pie, box, scatter, line or correlation heatmap; configure the allowed columns, filters and settings. Download interactive HTML or use Plotly's chart toolbar for image export.
7. Data Preprocessing: use a separate copy of the working dataset to impute or drop missing values, apply label/one-hot encoding, or standard/min-max scaling. Review encoding mappings and history.
8. Export & Download: export raw, working or preprocessed data (CSV/XLSX), quality comparison and column quality CSVs, analysis HTML/PDF, and the last interactive chart.

## Dataset versions

- **Raw:** immutable in the session, as parsed from the upload.
- **Working:** starts as a copy of raw. Cleaning operations update it and record history. To avoid stale results, a cleaning change invalidates earlier preprocessing and the stored chart.
- **Preprocessed:** a separate copy of working. Transformations never modify the raw or working version, so analysis results use interpretable measurements rather than encoded/scaled data.

A new upload or worksheet starts a new analysis. Session work is not durable after restarting the app; download any needed data or reports first.

## Survey-specific cleaning and interpretation

In Data Cleaning, choose Preview survey cleanup, inspect the rule history, then Apply reviewed survey cleanup. The original workbook is preserved. The workflow:
- Keeps the first non-suffix response per base ResponseId, removing appended duplicate records rather than counting equal answers from distinct respondents as duplicates.
- Converts reviewed whole-cell missing markers, trims inconsistent text and preserves the most common spelling.
- Maps age 42 to its age band, converts valid numeric text and masks invalid age/experience/job satisfaction entries; the experience rule includes an explicit 80-year upper-bound assumption.
- Masks nonpositive and documented sentinel-like annual converted compensation entries; optional raw Compensation extreme-value masking is disabled by default, as the value was not verified.
- Trims/deduplicates multi-selection tokens. Unanswered survey questions remain missing; no blanket imputation.
- Uses non-missing respondents for single-answer percentages and answering respondents for multiple-answer percentages. Multiple-answer percentages may add to more than 100%.
- Uses ConvertedCompYearly for annual compensation analysis, because raw Compensation values lack a common currency basis.
- Treats statistical outliers as review candidates rather than automatically invalid records.

Expected results for the supplied Student Dataset:
- Raw: 10,080 rows, 24 columns, 103,068 missing cells, 43 extra exact duplicate rows.
- Reviewed working: 10,000 rows, zero extra exact duplicate rows, zero repeated base IDs; 102,713 missing cells with optional Compensation masking off.
- Q6: 2,952 / 9,595 (30.77%) age 25–34, and 1,498 / 6,702 (22.35%) United States of America.

## Code organization

| File | Responsibility |
| --- | --- |
| app.py | File upload, session state, navigation, dashboard |
| modules/data_loader.py | CSV/XLSX parsing and display-safe copies |
| modules/column_roles.py | Identifier detection and role suggestions |
| modules/data_explorer.py | Dataset exploration |
| modules/data_cleaning.py | Interactive cleaning and history |
| modules/operations.py | Reusable missing handling, type conversion, IQR, encoding and scaling |
| modules/analytics.py | Numerical statistics, frequency and group-by calculations |
| modules/filters.py | Raw/working selection and interactive filtering |
| modules/eda.py | General analysis interface |
| modules/visualization.py | Seven interactive chart types |
| modules/preprocessing.py | Configurable preprocessing and mappings |
| modules/survey_cleaning.py | Reviewed survey-only cleaning rules |
| modules/survey_analysis.py | Survey question calculations and evidence |
| modules/data_quality.py | Quality metrics and profiles |
| modules/export.py | Data exports and analysis reports |
| .streamlit/config.toml | Application theme |
| tests/validate_project.py | Reproducible calculation and export checks |
| validation_data/new_sales_validation.csv | Independent synthetic validation dataset |

## Validate

```powershell
python tests/validate_project.py
```

The validation runs on the synthetic sales dataset and the original survey if it is in data/. You can also pass the path to the survey workbook as a command argument. The independent dataset includes a duplicate, missing values, date strings, low-cardinality groups, multi-selection text, an outlier and leading-zero order IDs. The tests cover CSV/XLSX reading, quality measures, missing-value strategies, conversion, IQR, frequency, aggregation, descriptive statistics, label/one-hot encoding, scaling, report generation and the 22 survey answers.

To complete an end-to-end UI check, upload the sales CSV, remove its one duplicate (21 -> 20 rows), apply median filling to Units, convert OrderDate to Datetime, inspect the Units outlier, try all seven charts, test encoding and scaling, and download the datasets and reports. The survey-only panel/questions should not appear. Re-upload the survey when finished.

## Limitations and responsible use

- Supported spreadsheet format: .xlsx (not legacy .xls).
- Suggested roles and ID detection are heuristic, not guaranteed semantic classification. Review choices before applying changes; dates and numbers stored in text may need type conversion.
- Use meaningful measurements, especially for scaling and correlations. Label codes are not ordinal quantities. The selected preprocessing fits the current dataset; a predictive modeling workflow would fit transforms on training data only.
- Generic multiple-choice analysis splits selections only when the user requests it. Generic encoding treats stored categorical values as categories.
- One-hot encoding limits each selected column to 100 categories and a combined 500 features to avoid unwieldy tables.
- Statistical outlier detection does not prove values are invalid; missing response handling depends on the context.
- Report PDF tables may abbreviate long values, while HTML retains the full text. Interactive chart HTML is self-contained.
