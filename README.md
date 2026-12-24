# Data Analysis Studio

A Streamlit application for interactive analysis of uploaded CSV and Excel (.xlsx) datasets. All analysis operations use the uploaded dataset and user-selected columns. No case-study questions or answers are embedded in the app.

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

1. Upload a CSV or XLSX in the sidebar. For Excel, select the correct worksheet. CSV separator and encoding can be selected.
2. Dashboard: review dimensions, missing cells, excess duplicate rows and completeness for raw or working data.
3. Data Explorer: examine first/last rows, stored types, suggested roles and summary statistics.
4. Data Cleaning: review missing values, select a treatment, inspect duplicate groups (all columns, selected columns or normalized keys), standardize text, convert types with preview, detect potential outliers using IQR, and define custom value/range/category/multiple-selection rules. Review history and reset if needed.
5. EDA: select numerical summaries, frequency distributions, group-by aggregation, correlations and cross-tabulations. Use the interactive filters to narrow the data. Choose measurements, aggregations, group labels and chart settings at runtime.
6. Visualization: choose from histogram, bar, pie, box, scatter, line or correlation heatmap; configure the allowed columns, filters and settings. Download interactive HTML or use Plotly's chart toolbar for image export.
7. Data Preprocessing: use a separate copy of the working dataset to impute or drop missing values, apply label/one-hot encoding, or standard/min-max scaling. Review encoding mappings and history.
8. Export & Download: export raw, working or preprocessed data (CSV/XLSX), quality comparison and column quality CSVs, analysis HTML/PDF, and the last interactive chart.

## Dataset versions

- **Raw:** immutable in the session, as parsed from the upload.
- **Working:** starts as a copy of raw. Cleaning operations update it and record history. To avoid stale results, a cleaning change invalidates earlier preprocessing and the stored chart.
- **Preprocessed:** a separate copy of working. Transformations never modify the raw or working version, so analysis results use interpretable measurements rather than encoded/scaled data.

A new upload or worksheet starts a new analysis. Session work is not durable after restarting the app; download any needed data or reports first.

## User-controlled cleaning and analysis

- Review candidate duplicates before removal. Normalized key matching accepts any key column and an optional literal suffix; missing keys are not matched.
- Select columns and markers when converting placeholder text to missing values.
- Define exact replacements, allowed categories, numerical bounds and multiple-selection separators in Custom Rules; review each change before applying it.
- Missing values may represent genuine nonresponses. Decide whether to preserve, impute or exclude them using the context.
- Use EDA Group-by & Aggregation to select grouping and measurement columns, aggregation, minimum valid observations, and a chart. Relationships includes correlations and cross-tabulation counts or percentages.
- Multi-selection percentages count answering records; they may sum above 100%. Statistical outliers are review candidates, not automatic errors.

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
| modules/data_quality.py | Quality metrics and profiles |
| modules/export.py | Data exports and analysis reports |
| .streamlit/config.toml | Application theme |
| tests/validate_project.py | Reproducible calculation and export checks |
| validation_data/new_sales_validation.csv | Independent synthetic validation dataset |

## Validate

```powershell
python tests/validate_project.py
```

The validation runs on the independent synthetic sales dataset. To additionally check any CSV or XLSX, pass its path and (for Excel) optional sheet name: `python tests/validate_project.py "path/to/file.xlsx" "Sheet1"`. The independent dataset includes a duplicate, missing values, date strings, low-cardinality groups, multi-selection text, an outlier and leading-zero order IDs. The tests cover CSV/XLSX reading, quality measures, missing-value strategies, conversion, IQR, frequency, aggregation, descriptive statistics, label/one-hot encoding, scaling, report generation and generic configurable cleaning rules.

To complete an end-to-end UI check, upload the sales CSV, remove its one duplicate (21 -> 20 rows), apply median filling to Units, convert OrderDate to Datetime, inspect the Units outlier, try all seven charts, test encoding and scaling, and download the datasets and reports. Repeat with another file to verify all selectors update to the uploaded columns.

## Limitations and responsible use

- Supported spreadsheet format: .xlsx (not legacy .xls).
- Suggested roles and ID detection are heuristic, not guaranteed semantic classification. Review choices before applying changes; dates and numbers stored in text may need type conversion.
- Use meaningful measurements, especially for scaling and correlations. Label codes are not ordinal quantities. The selected preprocessing fits the current dataset; a predictive modeling workflow would fit transforms on training data only.
- Generic multiple-choice analysis splits selections only when the user requests it. Generic encoding treats stored categorical values as categories.
- One-hot encoding limits each selected column to 100 categories and a combined 500 features to avoid unwieldy tables.
- Statistical outlier detection does not prove values are invalid; missing response handling depends on the context.
- Report PDF tables may abbreviate long values, while HTML retains the full text. Interactive chart HTML is self-contained.
