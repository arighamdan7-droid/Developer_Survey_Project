"""Heuristic suggestions; these never convert input cells automatically."""
import re
import pandas as pd


def is_identifier(column):
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(column))
    tokens = set(re.split(r"[^a-z0-9]+", name.casefold()))
    return bool(tokens & {"id", "identifier", "uuid", "guid"})


def analysis_columns(df):
    return [c for c in df.columns if not is_identifier(c)]


def chart_category_columns(df):
    return [
        c for c in analysis_columns(df)
        if not pd.api.types.is_numeric_dtype(df[c])
        or df[c].nunique() <= 30
    ]


def semantic_profile(df):
    rows = []
    for column in df.columns:
        series = df[column]
        valid = series.dropna()
        unique = int(series.nunique())
        numeric_ratio = 0.0
        if is_identifier(column):
            role = "Identifier (name-based)"
        elif valid.empty:
            role = "Empty"
        elif pd.api.types.is_datetime64_any_dtype(series):
            role = "Datetime"
        elif pd.api.types.is_bool_dtype(series):
            role = "Categorical / Boolean"
        elif pd.api.types.is_numeric_dtype(series):
            role = "Numerical"
            numeric_ratio = 100.0
        else:
            text = valid.astype("string")
            numeric_ratio = round(
                pd.to_numeric(text, errors="coerce").notna().mean() * 100, 2
            )
            semicolon_ratio = text.str.contains(
                ";", regex=False, na=False
            ).mean()
            if numeric_ratio >= 85:
                role = "Numeric-like (review conversion)"
            elif semicolon_ratio >= 0.05:
                role = "Possible multiple selections"
            elif len(valid) >= 20 and unique / len(valid) >= 0.8:
                role = "High-cardinality text"
            else:
                role = "Categorical / Text"

        rows.append({
            "Column": column,
            "Suggested Role": role,
            "Numeric-like %": numeric_ratio
        })
    return pd.DataFrame(rows)
