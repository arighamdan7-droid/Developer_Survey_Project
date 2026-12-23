"""Run from the project root: python tests/validate_project.py."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from modules.data_loader import load_dataset, get_excel_sheets
from modules.analytics import frequency_table, group_table, statistics_table, numeric_columns
from modules.operations import handle_missing, convert_column, iqr_outliers, encode_columns, scale_columns
from modules.data_quality import dataset_metrics, quality_profile
from modules.survey_cleaning import clean_survey, is_survey_dataset, normalize_id
from modules.survey_analysis import build_answers
from modules.export import excel_export, report_tables, create_html_report, create_pdf_report

ROOT = Path(__file__).resolve().parents[1]

def test_generic():
    path = ROOT / "validation_data/new_sales_validation.csv"
    raw = load_dataset(path.read_bytes(), path.name)
    assert raw.shape == (21, 9) and raw["OrderID"].iloc[0] == "001"
    assert raw.duplicated().sum() == 1 and not is_survey_dataset(raw)
    assert "OrderID" not in numeric_columns(raw)
    working = raw.drop_duplicates().copy()
    assert len(working) == 20
    assert working["Units"].isna().sum() == 1
    cleaned = handle_missing(working, "Units", "Median")
    assert cleaned["Units"].isna().sum() == 0 and working["Units"].isna().sum() == 1
    assert handle_missing(working, "Region", "Constant", "Unspecified")["Region"].isna().sum() == 0
    assert handle_missing(working, "Units", "Mean")["Units"].isna().sum() == 0
    assert handle_missing(working, "Units", "Mode")["Units"].isna().sum() == 0
    assert len(handle_missing(working, "Units", "Drop rows")) == 19
    try:
        handle_missing(working, "Units", "Constant", "inf")
    except ValueError:
        pass
    else:
        raise AssertionError("Infinite replacement was accepted")
    dates = convert_column(cleaned["OrderDate"], "Datetime")
    assert dates.notna().all()
    assert convert_column(pd.Series(["1", "1.5", "invalid"]), "Integer").notna().sum() == 1
    q1, q3, lo, hi, mask, n = iqr_outliers(working["Units"])
    assert mask.sum() == 1 and working.loc[mask, "OrderID"].tolist() == ["015"]
    freq, n = frequency_table(working["Features"], True)
    assert n == 19 and freq.loc[freq.Category == "Gift", "Count"].iloc[0] == 12
    groups = group_table(working, "Region", "Revenue", "Sum")
    assert np.isclose(groups.Value.sum(), working.Revenue.sum())
    stats = statistics_table(working, ["Units"])
    assert stats["Valid Count"].iloc[0] == 19
    assert np.isclose(stats["Median"].iloc[0], working.Units.median())
    labels, mapping = encode_columns(working, ["Region"], "Label Encoding")
    assert labels.Region.isna().sum() == 1 and len(mapping) == 3
    hot, mapping = encode_columns(working, ["Region"], "One-Hot Encoding")
    hot_cols = [name for name in hot.columns if name.startswith("Region__")]
    assert len(hot_cols) == 3 and hot[hot_cols].isna().all(axis=1).sum() == 1
    assert (hot.loc[working.Region.notna(), hot_cols].sum(axis=1) == 1).all()
    scaled = scale_columns(cleaned, ["Units"], "StandardScaler")
    assert abs(scaled.Units.mean()) < 1e-9 and abs(scaled.Units.std(ddof=0)-1) < 1e-9
    minmax = scale_columns(cleaned, ["Units"], "MinMaxScaler")
    assert np.isclose(minmax.Units.min(), 0) and np.isclose(minmax.Units.max(), 1)
    assert dataset_metrics(raw)["Extra Duplicate Rows"] == 1
    assert len(quality_profile(working)) == 9
    excel = excel_export(working)
    assert get_excel_sheets(excel) == ["Dataset"]
    reloaded = load_dataset(excel, "validation.xlsx", "Dataset")
    assert reloaded.shape == working.shape and reloaded.OrderID.iloc[0] == "001"
    tables = report_tables(raw, working, {})
    assert "Data Quality Comparison" in create_html_report(tables, path.name)
    assert create_pdf_report(tables, path.name).startswith(b"%PDF")
    print("PASS: independent sales CSV/XLSX, cleaning, IQR, EDA, encoding, scaling, HTML/PDF.")

def test_survey(path):
    raw = load_dataset(path.read_bytes(), path.name, "Student Dataset")
    assert raw.shape == (10080, 24) and raw.duplicated().sum() == 43
    raw_missing = int(raw.isna().sum().sum())
    assert raw_missing == 103068
    working, log = clean_survey(raw)
    assert working.shape == (10000, 24) and working.duplicated().sum() == 0
    assert not normalize_id(working.ResponseId).duplicated().any()
    assert int(working.isna().sum().sum()) == 102713
    assert len(raw) == 10080
    answers = build_answers(raw, working)
    assert len(answers) == 22 and "2,952" in answers[5]["answer"]
    state = {"raw_df": raw, "cleaned_df": working, "history": [{"Operation":"Apply reviewed survey cleanup"}]}
    tables = report_tables(raw, working, state)
    assert any(name == "Survey Questions and Answers" and len(table) == 22 for name, table in tables)
    assert create_pdf_report(tables, path.name).startswith(b"%PDF")
    print("PASS: survey 10,080 -> 10,000, no duplicate IDs, 22 answers, PDF report.")
    print("Missing cells preserved:", int(working.isna().sum().sum()))
    print("Q6:", answers[5]["answer"])

if __name__ == "__main__":
    test_generic()
    candidates = list((ROOT / "data").glob("StackOverflow_Developer_Survey_2026_Dataset.xlsx"))
    if len(sys.argv) > 1:
        candidates = [Path(sys.argv[1])]
    if candidates:
        test_survey(candidates[0])
    else:
        print("Survey workbook not found; pass its path to run the survey tests.")
    print("ALL AVAILABLE TESTS PASSED")
