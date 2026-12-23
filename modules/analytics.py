"""Pure analysis helpers shared by EDA, charts and reports."""
import pandas as pd
import numpy as np
from modules.column_roles import is_identifier


def numeric_columns(df):
    return [c for c in df.select_dtypes(include="number").columns if not is_identifier(c)]


def numeric_values(series):
    return pd.to_numeric(
        series, errors="coerce"
    ).replace([np.inf, -np.inf], np.nan)


def frequency_table(series, multi=False):

    valid = series.dropna().astype(str)

    if multi:

        responses = [
            list(dict.fromkeys(
                token.strip()
                for token in value.split(";")
                if token.strip()
            ))
            for value in valid
        ]

        responses = [row for row in responses if row]

        denominator = len(responses)

        tokens = [
            token
            for row in responses
            for token in row
        ]

        counts = pd.Series(
            tokens, dtype="string"
        ).value_counts()

    else:

        denominator = len(valid)
        counts = valid.value_counts()

    result = pd.DataFrame({
        "Category": counts.index.astype(str),
        "Count": counts.values
    })

    result["Percentage"] = (
        (result["Count"] / denominator * 100).round(2)
        if denominator
        else 0.0
    )

    return result, denominator


def group_table(df, group, metric=None, aggregation="Mean"):

    temp = pd.DataFrame({
        "Group": df[group].astype("string")
    })

    if metric is None:

        result = temp.groupby(
            "Group", dropna=False, sort=False
        ).size()

    else:

        temp["Measurement"] = numeric_values(df[metric])

        grouped = temp.groupby(
            "Group", dropna=False, sort=False
        )["Measurement"]

        if aggregation == "Sum":
            result = grouped.sum(min_count=1)
        else:
            result = grouped.agg(aggregation.lower())

    return result.rename("Value").reset_index()


def statistics_table(df, columns):
    rows = []

    for column in columns:

        values = numeric_values(df[column]).dropna()

        counts = values.value_counts()

        if counts.empty:
            mode = "N/A"

        else:
            modes = counts[counts == counts.iloc[0]].index
            mode = ", ".join(str(v) for v in modes[:3])

            if len(modes) > 3:
                mode += f" (+{len(modes) - 3} tied)"

        rows.append({
            "Column": column,
            "Valid Count": len(values),
            "Mean": values.mean(),
            "Median": values.median(),
            "Mode": mode,
            "Standard Deviation": values.std(),
            "Minimum": values.min(),
            "Maximum": values.max()
        })

    return pd.DataFrame(rows).round(3)
