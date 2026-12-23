from pathlib import Path
from io import BytesIO
import pandas as pd
from modules.column_roles import is_identifier


def get_excel_sheets(file_bytes):
    with pd.ExcelFile(
        BytesIO(file_bytes), engine="openpyxl"
    ) as workbook:
        return workbook.sheet_names


def load_dataset(
    file_bytes,
    file_name,
    sheet_name=None,
    separator=",",
    encoding="utf-8-sig"
):
    extension = Path(file_name).suffix.lower()

    if extension == ".csv":
        # Keep identifier strings (e.g., "00123") intact.
        headers = pd.read_csv(BytesIO(file_bytes), sep=separator, encoding=encoding, nrows=0).columns
        id_types = {column: "string" for column in headers if is_identifier(column)}
        df = pd.read_csv(
            BytesIO(file_bytes),
            sep=separator,
            encoding=encoding,
            keep_default_na=False,
            na_values=[""],
            low_memory=False,
            dtype=id_types
        )

    elif extension == ".xlsx":
        df = pd.read_excel(
            BytesIO(file_bytes),
            sheet_name=0 if sheet_name is None else sheet_name,
            engine="openpyxl",
            keep_default_na=False,
            na_values=[""],
            dtype=object
        ).infer_objects()

    else:
        raise ValueError("Unsupported file format.")

    if df.empty:
        raise ValueError("The selected dataset is empty.")

    return df


def display_safe(df):
    result = df.copy()

    for column in result.columns:
        if pd.api.types.is_object_dtype(result[column]):
            result[column] = result[column].astype("string")

    return result
