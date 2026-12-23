"""Reusable data transformations. Every operation returns a separate data frame."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler, MinMaxScaler


def handle_missing(df, column, strategy, constant=None):
    result = df.copy(deep=True)
    s = result[column]
    if strategy == "Drop rows":
        return result.dropna(subset=[column]).copy()
    if strategy in ("Mean", "Median"):
        values = pd.to_numeric(s, errors="raise").astype("Float64")
        finite = values.replace([np.inf, -np.inf], pd.NA)
        replacement = finite.mean() if strategy == "Mean" else finite.median()
        if pd.isna(replacement):
            raise ValueError("No finite replacement is available.")
        result[column] = values.fillna(replacement)
    elif strategy == "Mode":
        modes = s.mode(dropna=True)
        if modes.empty:
            raise ValueError("No valid mode available.")
        result[column] = s.fillna(modes.iloc[0])
    elif strategy == "Constant":
        if constant is None or not constant.strip():
            raise ValueError("Enter a replacement value.")
        if pd.api.types.is_bool_dtype(s):
            choices = {"true": True, "false": False}
            if constant.strip().lower() not in choices:
                raise ValueError("Enter true or false.")
            replacement = choices[constant.strip().lower()]
        elif pd.api.types.is_numeric_dtype(s):
            replacement = float(constant)
            if not np.isfinite(replacement):
                raise ValueError("Enter a finite numerical value.")
            s = s.astype("Float64")
        elif pd.api.types.is_datetime64_any_dtype(s):
            replacement = pd.Timestamp(constant)
            if pd.isna(replacement):
                raise ValueError("Enter a valid date.")
        else:
            replacement = constant
            s = s.astype(object)
        result[column] = s.fillna(replacement)
    else:
        raise ValueError("Unknown missing value strategy.")
    return result


def convert_column(series, target):
    if target == "Numeric":
        return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
    if target == "Integer":
        values = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
        valid = values.mod(1).eq(0) & values.ge(-(2**63)) & values.lt(2**63)
        return values.where(valid).astype("Int64")
    if target == "Datetime":
        # Parse dates as dates, not arbitrary numbers as Unix nanoseconds.
        if pd.api.types.is_datetime64_any_dtype(series):
            return series.copy()
        return pd.to_datetime(series.astype("string"), errors="coerce", format="mixed")
    if target == "Text":
        return series.astype("string")
    raise ValueError("Unknown target type.")


def iqr_outliers(series, multiplier=1.5):
    numbers = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
    valid = numbers.dropna()
    if len(valid) < 4:
        raise ValueError("At least four valid numerical values are required.")
    q1, q3 = valid.quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - multiplier * iqr, q3 + multiplier * iqr
    mask = (numbers.lt(lower) | numbers.gt(upper)).fillna(False)
    return q1, q3, lower, upper, mask, len(valid)


def encode_columns(df, selected, method):
    result = df.copy(deep=True)
    mappings = []
    if method == "One-Hot Encoding":
        counts = [result[column].dropna().astype(str).nunique() for column in selected]
        if any(count > 100 for count in counts) or sum(counts) > 500:
            raise ValueError("Too many categories. Select fewer or lower-cardinality columns.")
    for column in selected:
        valid = result[column].notna()
        if not valid.any():
            raise ValueError(f"{column} has no valid values.")
        values = result.loc[valid, column].astype(str).to_numpy()
        if method == "Label Encoding":
            encoder = LabelEncoder()
            output = pd.Series(pd.NA, index=result.index, dtype="Int64")
            output.loc[valid] = encoder.fit_transform(values)
            result[column] = output
            mappings.extend({"Column": column, "Category": str(category), "Encoded Value": str(i)}
                            for i, category in enumerate(encoder.classes_))
        elif method == "One-Hot Encoding":
            encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore", dtype=np.int8)
            matrix = encoder.fit_transform(values.reshape(-1, 1))
            features = {}
            for i, category in enumerate(encoder.categories_[0]):
                base = f"{column}__{str(category)[:80]}"
                name, counter = base, 1
                while name in result.columns or name in features:
                    name, counter = f"{base}_{counter}", counter + 1
                output = pd.Series(pd.NA, index=result.index, dtype="Int64")
                output.loc[valid] = matrix[:, i]
                features[name] = output
                mappings.append({"Column": column, "Category": str(category), "Encoded Value": name})
            result = pd.concat([result.drop(columns=[column]), pd.DataFrame(features, index=result.index)], axis=1)
        else:
            raise ValueError("Unknown encoding method.")
    return result, mappings


def scale_columns(df, selected, method):
    result = df.copy(deep=True)
    if method not in ("StandardScaler", "MinMaxScaler"):
        raise ValueError("Unknown scaling method.")
    for column in selected:
        values = pd.to_numeric(result[column], errors="coerce").astype(float)
        valid = values.notna()
        if not valid.any():
            raise ValueError(f"{column} has no valid numerical values.")
        if not np.isfinite(values.loc[valid]).all():
            raise ValueError(f"Clean non-finite values in {column} first.")
        scaler = StandardScaler() if method == "StandardScaler" else MinMaxScaler()
        output = pd.Series(np.nan, index=result.index, dtype=float)
        output.loc[valid] = scaler.fit_transform(values.loc[valid].to_numpy().reshape(-1, 1)).ravel()
        result[column] = output
    return result
