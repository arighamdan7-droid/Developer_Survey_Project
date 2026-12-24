import streamlit as st
import pandas as pd
import numpy as np
from collections import Counter

from modules.data_loader import display_safe
from modules.operations import (handle_missing, convert_column, iqr_outliers,
                                key_duplicate_masks, exact_value_mask,
                                invalid_numeric_mask, normalize_tokens)
from modules.column_roles import analysis_columns


def missing_count(df):
    return int(df.isna().sum().sum())


def apply_change(result, operation):

    before = st.session_state.cleaned_df

    if result.empty:
        st.warning("This operation would remove all records.")
        return

    st.session_state.history.append({
        "Operation": operation,
        "Rows Before": len(before),
        "Rows After": len(result),
        "Missing Before": missing_count(before),
        "Missing After": missing_count(result)
    })

    st.session_state.cleaned_df = result.copy(deep=True)
    st.session_state.preprocessed_df = None
    for key in ("preprocess_history", "encoding_mappings", "preprocessing_message", "last_chart"):
        st.session_state.pop(key, None)

    st.session_state.cleaning_notice = (
        st.session_state.dataset_key,
        operation
    )

    st.rerun()


def missing_values_section(df):

    st.subheader("Missing Values Report")

    report = pd.DataFrame({
        "Column": df.columns,
        "Missing Count": df.isna().sum().values,
        "Missing Percentage": (
            df.isna().mean().values * 100
        ).round(2)
    }).sort_values(
        "Missing Percentage", ascending=False
    )

    st.dataframe(report, hide_index=True, width="stretch")

    st.subheader("Handle Missing Values")

    column = st.selectbox(
        "Select column",
        df.columns,
        key="missing_column"
    )

    count = int(df[column].isna().sum())

    st.write(f"Missing values in {column}: {count:,}")

    strategies = [
        "Drop rows",
        "Fill with mode",
        "Fill with constant"
    ]

    if (
        pd.api.types.is_numeric_dtype(df[column])
        and not pd.api.types.is_bool_dtype(df[column])
    ):
        strategies.extend([
            "Fill with mean",
            "Fill with median"
        ])

    strategy = st.selectbox(
        "Treatment strategy",
        strategies
    )

    constant = None

    if strategy == "Fill with constant":
        constant = st.text_input("Replacement value")

    if st.button(
        "Apply missing value treatment",
        disabled=count == 0
    ):
        try:
            result = handle_missing(df, column, strategy.removeprefix("Fill with ").capitalize() if strategy != "Drop rows" else strategy, constant)

            apply_change(
                result,
                f"{strategy}: {column}"
            )

        except Exception as error:
            st.error(str(error))

    st.divider()

    st.subheader("Hidden Missing Values")

    columns = st.multiselect(
        "Columns to inspect for missing markers",
        df.columns,
        key="hidden_columns"
    )

    marker_input = st.text_input(
        "Missing markers (comma-separated)",
        value="Unknown, N/A, Not Specified"
    )

    markers = {
        item.strip().casefold()
        for item in marker_input.split(",")
        if item.strip()
    }

    include_blank = st.checkbox(
        "Include whitespace-only strings",
        value=True
    )

    if include_blank:
        markers.add("")

    masks = {}
    records = []

    for column in columns:

        mask = df[column].map(
            lambda value: (
                isinstance(value, str)
                and value.strip().casefold() in markers
            )
        )

        masks[column] = mask

        records.append({
            "Column": column,
            "Hidden Missing": int(mask.sum())
        })

    total = sum(row["Hidden Missing"] for row in records)

    if records:
        st.dataframe(
            pd.DataFrame(records),
            hide_index=True,
            width="stretch"
        )

    if st.button(
        f"Convert {total} markers to missing values",
        disabled=total == 0
    ):
        result = df.copy(deep=True)

        for column, mask in masks.items():
            result.loc[mask, column] = pd.NA

        apply_change(
            result,
            "Convert selected missing markers"
        )


def duplicates_section(df):

    st.subheader("Duplicate Detection")

    method = st.radio(
        "Duplicate matching method",
        ["All columns", "Selected columns", "Normalized key"],
        horizontal=True
    )

    if method == "Normalized key":
        key_column = st.selectbox("Key column", df.columns, key="duplicate_key")
        suffix = st.text_input("Optional duplicate suffix (literal)", key="duplicate_suffix")
        st.caption("Compare trimmed keys; if a suffix is supplied, ignore it at the end and prefer the first record without it. Empty keys are not matched.")
        duplicates, candidates = key_duplicate_masks(df[key_column], suffix)
        detail = f"{method}: {key_column}, suffix={suffix!r}"
    else:
        selected_columns = list(df.columns) if method == "All columns" else st.multiselect(
            "Columns used for matching", df.columns, default=list(df.columns))
        if not selected_columns:
            st.warning("Select at least one column.")
            return
        duplicates = df.duplicated(subset=selected_columns, keep="first")
        candidates = df.duplicated(subset=selected_columns, keep=False)
        detail = f"{method}: {', '.join(selected_columns)}"

    count = int(duplicates.sum())

    c1, c2 = st.columns(2)
    c1.metric("Extra Duplicate Rows", count)
    c2.metric("Rows in Duplicate Groups", int(candidates.sum()))

    st.dataframe(
        display_safe(df.loc[candidates].head(100)),
        width="stretch"
    )

    confirmed = True

    if method != "All columns":
        st.warning(
            "Matching selected columns may also identify "
            "different people or legitimate records."
        )

        confirmed = st.checkbox(
            "I have reviewed these duplicate groups"
        )

    if st.button(
        "Remove duplicates",
        disabled=(count == 0 or not confirmed)
    ):
        result = df.loc[~duplicates].copy()
        apply_change(result, f"Remove duplicates using {detail}")


def text_section(df):

    st.subheader("Text Standardization")

    column = st.selectbox(
        "Select text column",
        df.columns,
        key="text_column"
    )

    strings = [
        value for value in df[column]
        if isinstance(value, str)
    ]

    if not strings:
        st.info("No text values were found.")
        return

    groups = {}

    for value in strings:

        key = value.strip().casefold()

        if key not in groups:
            groups[key] = Counter()

        groups[key][value] += 1

    variations = []

    for key, values in groups.items():

        if (
            len(values) > 1
            or any(value != value.strip() for value in values)
        ):
            variations.append({
                "Normalized Value": key,
                "Original Variants": " | ".join(
                    repr(value) for value in values
                ),
                "Rows": sum(values.values())
            })

    if variations:
        st.dataframe(
            pd.DataFrame(variations).head(100),
            hide_index=True,
            width="stretch"
        )
    else:
        st.info("No case or whitespace variants detected.")

    method = st.selectbox(
        "Text normalization method",
        [
            "Trim spaces",
            "Trim and lowercase",
            "Trim and use most common spelling"
        ]
    )

    canonical = {}

    for key, values in groups.items():

        spellings = Counter()

        for value, count in values.items():
            spellings[value.strip()] += count

        canonical[key] = spellings.most_common(1)[0][0]

    def normalize(value):

        if not isinstance(value, str):
            return value

        if method == "Trim spaces":
            return value.strip()

        if method == "Trim and lowercase":
            return value.strip().lower()

        return canonical[value.strip().casefold()]

    preview = df[column].map(normalize)

    changed = sum(
        isinstance(old, str) and old != new
        for old, new in zip(df[column], preview)
    )

    st.metric("Values to change", changed)

    if st.button(
        "Apply text standardization",
        disabled=changed == 0
    ):
        result = df.copy(deep=True)
        result[column] = preview

        apply_change(
            result,
            f"{method}: {column}"
        )


def conversion_section(df):

    st.subheader("Data Type Conversion")

    column = st.selectbox(
        "Column to convert",
        df.columns,
        key="conversion_column"
    )

    target = st.selectbox(
        "Target data type",
        ["Numeric", "Integer", "Text", "Datetime"]
    )

    st.write(f"Current type: {df[column].dtype}")

    try:

        converted = convert_column(df[column], target)

        invalid = df[column].notna() & converted.isna()

        invalid_count = int(invalid.sum())

        st.write(f"New type: {converted.dtype}")

        st.metric(
            "Values that would become missing",
            invalid_count
        )

        if invalid_count:

            st.dataframe(
                display_safe(df.loc[invalid, [column]].head(30)),
                width="stretch"
            )

        confirmed = True

        if invalid_count:

            confirmed = st.checkbox(
                "Allow unconvertible values to become missing",
                key="conversion_confirmed"
            )

        if st.button(
            "Apply type conversion",
            disabled=not confirmed
        ):

            result = df.copy(deep=True)
            result[column] = converted

            apply_change(
                result,
                f"Convert {column} to {target}"
            )

    except Exception as error:
        st.error(f"Conversion failed: {error}")


def outliers_section(df):

    st.subheader("IQR Outlier Detection")

    eligible = [
        c for c in analysis_columns(df)
        if not pd.api.types.is_datetime64_any_dtype(df[c])
        and not pd.api.types.is_bool_dtype(df[c])
        and pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan).notna().sum() >= 4
    ]
    if not eligible:
        st.info("No suitable numerical measurements found.")
        return
    column = st.selectbox("Select numerical measurement", eligible, key="outlier_column")
    st.caption("Numeric-like values are interpreted for this preview only.")

    multiplier = st.number_input(
        "IQR multiplier",
        min_value=0.5,
        max_value=5.0,
        value=1.5,
        step=0.5
    )

    q1, q3, lower, upper, mask, valid_count = iqr_outliers(df[column], multiplier)
    iqr = q3 - q1

    count = int(mask.sum())

    c1, c2, c3 = st.columns(3)

    c1.metric("Q1", f"{q1:,.2f}")
    c2.metric("Q3", f"{q3:,.2f}")
    c3.metric("IQR", f"{iqr:,.2f}")

    c4, c5, c6 = st.columns(3)

    c4.metric("Lower Bound", f"{lower:,.2f}")
    c5.metric("Upper Bound", f"{upper:,.2f}")
    c6.metric("Potential Outliers", count)

    st.caption(
        f"Valid numerical observations: {valid_count:,}. "
        f"Excluded observations: {len(df) - valid_count:,}."
    )

    if iqr == 0:
        st.warning(
            "IQR is zero. Interpret flagged values carefully."
        )

    st.dataframe(
        display_safe(df.loc[mask].head(100)),
        width="stretch"
    )

    st.info(
        "Statistical outliers are not automatically invalid "
        "and have not been removed."
    )



def custom_rules_section(df):
    st.subheader("Custom Cleaning Rules")
    st.caption("Choose a column, define a rule, review affected values and apply it only if appropriate.")
    column = st.selectbox("Column", df.columns, key="rule_column")
    rule = st.selectbox("Rule", ["Replace exact value", "Keep allowed categories",
                                 "Validate numeric range", "Normalize multiple selections"])
    values = df[column]
    scope = pd.Series(True, index=df.index)
    scope_detail = ""
    if st.checkbox("Apply only to selected categories in another column", key="rule_scope"):
        condition = st.selectbox("Condition column", df.columns, key="rule_condition")
        choices = sorted(df[condition].astype("string").dropna().unique().tolist())
        selected = st.multiselect("Condition values", choices, key="rule_condition_values")
        scope = df[condition].astype("string").isin(selected)
        scope_detail = f"; where {condition} in {selected!r}"
        if not selected:
            st.info("Select at least one condition value.")
            return
    try:
        if rule == "Replace exact value":
            old = st.text_input("Value to match")
            missing = st.checkbox("Replace with missing value", value=True)
            new = None if missing else st.text_input("Replacement")
            if not old.strip() or (new is not None and not new.strip()):
                return
            mask = exact_value_mask(values, old) & scope
            preview = values.mask(mask) if missing else values.astype(object).mask(mask, new)
            detail = f"{old!r} → {'missing' if missing else repr(new)}"
        elif rule == "Keep allowed categories":
            choices = sorted(values.astype("string").dropna().unique().tolist())
            if len(choices) > 250:
                st.warning("Too many distinct values. Use exact replacement or a numerical rule.")
                return
            allowed = st.multiselect("Allowed categories", choices, key="rule_allowed")
            if not allowed:
                st.info("Select valid categories; other nonmissing values will become missing.")
                return
            mask = values.notna() & ~values.astype("string").isin(allowed) & scope
            preview = values.mask(mask)
            detail = f"allowed: {', '.join(allowed)}"
        elif rule == "Validate numeric range":
            use_min = st.checkbox("Set minimum", key="rule_use_min")
            lower = st.number_input("Minimum", value=0.0, key="rule_min") if use_min else None
            lower_inc = st.checkbox("Include minimum", value=True) if use_min else True
            use_max = st.checkbox("Set maximum", key="rule_use_max")
            upper = st.number_input("Maximum", value=100.0, key="rule_max") if use_max else None
            upper_inc = st.checkbox("Include maximum", value=True) if use_max else True
            whole = st.checkbox("Require whole numbers")
            mask = invalid_numeric_mask(values, lower, upper, whole, lower_inc, upper_inc) & scope
            preview = values.mask(mask)
            detail = f"min={lower}, max={upper}, whole numbers={whole}"
        else:
            separator = st.text_input("Literal separator", value=";")
            if not separator:
                return
            normalized = normalize_tokens(values, separator)
            same = values.eq(normalized).fillna(False) | (values.isna() & normalized.isna())
            mask = ~same & scope
            preview = values.where(~mask, normalized)
            detail = f"separator={separator!r}"
        affected = int(mask.sum())
        st.metric("Values to change", affected)
        if affected:
            st.dataframe(display_safe(pd.DataFrame({"Before": values.loc[mask],
                                                     "After": preview.loc[mask]}).head(100)), width="stretch")
        confirmed = st.checkbox("I reviewed the proposed changes", key="rule_confirm")
        if st.button("Apply custom rule", disabled=not affected or not confirmed):
            result = df.copy(deep=True)
            result[column] = preview
            apply_change(result, f"{rule}: {column} ({detail}{scope_detail})")
    except Exception as error:
        st.error(f"Rule unavailable: {error}")


def show_data_cleaning():

    st.header("Data Cleaning")

    df = st.session_state.cleaned_df
    raw = st.session_state.raw_df

    notice = st.session_state.pop(
        "cleaning_notice", None
    )

    if notice and notice[0] == st.session_state.dataset_key:
        st.success(notice[1])

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Working Rows", f"{len(df):,}")
    c2.metric("Missing Cells", f"{missing_count(df):,}")
    c3.metric("Duplicate Rows", int(df.duplicated().sum()))
    c4.metric("Rows Removed", len(raw) - len(df))

    sections = st.tabs([
        "Missing Values",
        "Duplicates",
        "Text Formatting",
        "Data Types",
        "Outliers",
        "Custom Rules",
        "History"
    ])

    with sections[0]:
        missing_values_section(df)

    with sections[1]:
        duplicates_section(df)

    with sections[2]:
        text_section(df)

    with sections[3]:
        conversion_section(df)

    with sections[4]:
        try:
            outliers_section(df)
        except Exception as error:
            st.warning(f"IQR unavailable: {error}")

    with sections[5]:
        custom_rules_section(df)

    with sections[6]:

        st.subheader("Cleaning History")

        if st.session_state.history:

            st.dataframe(
                pd.DataFrame(st.session_state.history),
                hide_index=True,
                width="stretch"
            )

        else:
            st.info("No cleaning operations applied yet.")

        st.subheader("Reset Working Dataset")

        st.write(
            "Restore the working data from the original dataset."
        )

        if st.button("Reset all cleaning changes"):
            apply_change(
                raw.copy(deep=True),
                "Restore original dataset"
            )

