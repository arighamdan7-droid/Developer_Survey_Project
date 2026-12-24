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
from modules.operations import key_duplicate_masks, exact_value_mask, invalid_numeric_mask, normalize_tokens
from modules.export import excel_export, report_tables, create_html_report, create_pdf_report

ROOT = Path(__file__).resolve().parents[1]

def test_generic():
    path = ROOT / "validation_data/new_sales_validation.csv"
    raw = load_dataset(path.read_bytes(), path.name)
    assert raw.shape == (21, 9) and raw["OrderID"].iloc[0] == "001"
    assert raw.duplicated().sum() == 1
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

def test_rules():
    keys = pd.Series(["001-copy", "001", "002", None, None, "  ", "003", "003"], index=range(10, 18))
    extra, groups = key_duplicate_masks(keys, "-copy")
    assert extra[extra].index.tolist() == [10, 17]
    assert groups.sum() == 4
    values = pd.Series(["  A ", "a", "001", 1.0, pd.NA])
    assert exact_value_mask(values, "a").sum() == 2
    assert exact_value_mask(values, "1").sum() == 1
    invalid = invalid_numeric_mask(pd.Series([None, 0, 1, 1.5, 10, 11, "bad"]), 0, 10, True, False)
    assert invalid.tolist() == [False, True, False, True, False, True, True]
    tokens = normalize_tokens(pd.Series(["A ; B;A", None, " ; "]))
    assert tokens.iloc[0] == "A;B" and tokens.isna().sum() == 2
    df = pd.DataFrame({"Group name":["A", "A", "B", "B"], "Measure":[1, 3, 6, None]})
    assert group_table(df, "Group name", "Measure", "Mean").Value.tolist() == [2, 6]
    assert group_table(df, "Group name", "Measure", "Count").Value.tolist() == [2, 1]
    print("PASS: generic key matching, exact value rules, numeric validation, token cleanup and dynamic groups.")

def test_workbook(path, sheet=None):
    data = path.read_bytes()
    if path.suffix.lower() == ".xlsx" and sheet is None:
        sheet = get_excel_sheets(data)[0]
    raw = load_dataset(data, path.name, sheet)
    assert not raw.empty
    original = raw.copy(deep=True)
    working = raw.drop_duplicates().copy()
    assert working.duplicated().sum() == 0
    assert group_table(working, working.columns[0]).Value.sum() == len(working)
    tables = report_tables(raw, working, {})
    assert create_pdf_report(tables, path.name).startswith(b"%PDF")
    pd.testing.assert_frame_equal(raw, original)
    print(f"PASS: uploaded file {raw.shape[0]:,} rows × {raw.shape[1]} columns; generic duplicate removal, grouping and PDF.")

if __name__ == "__main__":
    test_generic()
    test_rules()
    if len(sys.argv) > 1:
        test_workbook(Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else None)
    print("ALL AVAILABLE TESTS PASSED")
