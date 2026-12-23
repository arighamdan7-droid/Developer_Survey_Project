import pandas as pd
import numpy as np
from modules.column_roles import is_identifier
from modules.operations import iqr_outliers


def dataset_metrics(df):

    total = df.shape[0] * df.shape[1]
    missing = int(df.isna().sum().sum())

    return {
        "Rows": len(df),
        "Columns": df.shape[1],
        "Total Cells": total,
        "Missing Cells": missing,
        "Completeness (%)": round(
            (total - missing) / total * 100, 2
        ) if total else 0,
        "Extra Duplicate Rows": int(
            df.duplicated().sum()
        )
    }


def quality_comparison(raw, working):

    before = dataset_metrics(raw)
    after = dataset_metrics(working)

    return pd.DataFrame([
        {
            "Metric": key,
            "Raw Dataset": before[key],
            "Working Dataset": after[key]
        }
        for key in before
    ])


def quality_profile(df):

    records = []

    markers = {
        "", "unknown", "n/a", "not specified"
    }

    for column in df.columns:

        series = df[column]

        strings = [
            value for value in series
            if isinstance(value, str)
        ]

        hidden = sum(
            value.strip().casefold() in markers
            for value in strings
        )

        whitespace = sum(
            value != value.strip()
            for value in strings
        )

        iqr_flags = None

        if (
            pd.api.types.is_numeric_dtype(series)
            and not pd.api.types.is_bool_dtype(series)
            and not is_identifier(column)
        ):

            values = series.replace(
                [np.inf, -np.inf], np.nan
            ).dropna()

            if len(values) >= 4:

                _, _, _, _, mask, _ = iqr_outliers(series)
                iqr_flags = int(mask.sum())

        records.append({
            "Column": column,
            "Data Type": str(series.dtype),
            "Missing": int(series.isna().sum()),
            "Missing %": round(
                series.isna().mean() * 100, 2
            ),
            "Unique": int(series.nunique()),
            "Possible Markers": int(hidden),
            "Whitespace Issues": int(whitespace),
            "IQR Flags": iqr_flags
        })

    return pd.DataFrame(records)
