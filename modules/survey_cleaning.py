import pandas as pd
import numpy as np
from collections import Counter

SURVEY_COLUMNS = [
    "ResponseId", "Age", "Country", "Education", "Employment",
    "Role", "WorkExp", "YearsCode", "Industry", "OrgSize",
    "JobSat", "Compensation", "ConvertedCompYearly",
    "LanguagesHaveWorkedWith", "LanguagesWantToWorkWith",
    "DatabasesHaveWorkedWith", "CloudPlatHaveWorkedWith",
    "WebFrameworkHaveWorkedWith", "DevIDEHaveWorkedWith",
    "AISelect", "AIDaily", "AISentiment", "AITrust",
    "AIWorkCurrentlyUse"
]

TEXT_COLUMNS = [
    "Country", "Education", "Employment", "Role", "Industry",
    "OrgSize", "AISentiment", "AITrust", "AIDaily"
]

MULTI_COLUMNS = [
    "LanguagesHaveWorkedWith", "LanguagesWantToWorkWith",
    "DatabasesHaveWorkedWith", "CloudPlatHaveWorkedWith",
    "WebFrameworkHaveWorkedWith", "DevIDEHaveWorkedWith",
    "AISelect", "AIWorkCurrentlyUse"
]

AGE_GROUPS = [
    "Under 18 years old", "18-24 years old", "25-34 years old",
    "35-44 years old", "45-54 years old", "55-64 years old",
    "65 years or older", "Prefer not to say"
]

AGE_UPPER = dict(zip(AGE_GROUPS[:6], [17, 24, 34, 44, 54, 64]))
MARKERS = {"unknown", "n/a", "not specified", ""}


def is_survey_dataset(df):
    return set(SURVEY_COLUMNS).issubset(df.columns)


def normalize_id(series):
    return series.astype("string").str.strip().str.replace(
        r"_DUP$", "", regex=True
    )


def count_differences(left, right):
    changed = 0
    for a, b in zip(left, right):
        if pd.isna(a) and pd.isna(b):
            continue
        if pd.isna(a) or pd.isna(b) or a != b:
            changed += 1
    return changed


def clean_survey(raw, mask_suspicious_compensation=False):

    if not is_survey_dataset(raw):
        raise ValueError("This dataset does not match the survey schema.")

    df = raw.copy(deep=True)
    log = []

    def replace_column(column, values, rule):
        changed = count_differences(df[column], values)
        if changed:
            log.append({
                "Column": column,
                "Rule": rule,
                "Changed": changed
            })
        df[column] = values

    base = normalize_id(df["ResponseId"])
    suffix = df["ResponseId"].astype("string").str.endswith("_DUP").fillna(False)
    ordered = pd.concat([df.loc[~suffix], df.loc[suffix]])
    ordered_keys = normalize_id(ordered["ResponseId"])
    duplicate = ordered_keys.notna() & ordered_keys.duplicated()
    dropped = ordered.index[duplicate]
    df = df.drop(index=dropped).copy()
    log.append({
        "Column": "ResponseId",
        "Rule": "Keep first non-suffix record per base ID",
        "Changed": len(dropped)
    })

    for column in SURVEY_COLUMNS[1:]:
        old = df[column]
        new = old.map(lambda v: pd.NA if isinstance(v, str) and v.strip().casefold() in MARKERS else v)
        replace_column(column, new, "Recognize whole-cell missing markers")

    for column in TEXT_COLUMNS:
        groups = {}
        for value in df[column].dropna():
            if isinstance(value, str):
                trimmed = value.strip()
                groups.setdefault(trimmed.casefold(), Counter())[trimmed] += 1
        canonical = {
            key: values.most_common(1)[0][0]
            for key, values in groups.items()
        }
        new = df[column].map(
            lambda v: canonical.get(v.strip().casefold(), v)
            if isinstance(v, str) else v
        )
        replace_column(column, new, "Trim and preserve most common spelling")

    def age_category(value):
        if pd.isna(value):
            return pd.NA
        text = str(value).strip()
        if text == "42":
            return "35-44 years old"
        if text in AGE_GROUPS:
            return text
        return pd.NA

    replace_column("Age", df["Age"].map(age_category), "Map 42 to age group; mask invalid categories")

    age_limit = df["Age"].map(AGE_UPPER)

    for column in ("WorkExp", "YearsCode"):
        source = df[column]
        if column == "YearsCode":
            source = source.map(
                lambda v: 50 if isinstance(v, str) and v.strip().casefold() == "fifty years" else v
            )
        numbers = pd.to_numeric(source, errors="coerce")
        replace_column(column, numbers.astype("Float64"), "Convert numeric text to numbers")
        bad = (numbers < 0) | (numbers > 80) | (age_limit.notna() & (numbers > age_limit))
        replace_column(column, df[column].mask(bad.fillna(False)), "Mask implausible experience: negative, >80, or exceeds age upper bound")

    scores = pd.to_numeric(df["JobSat"], errors="coerce")
    replace_column("JobSat", scores.where(scores.between(0, 10) & scores.mod(1).eq(0)).astype("Int64"), "Convert job satisfaction to observed 0-10 scale")

    salary = pd.to_numeric(df["ConvertedCompYearly"], errors="coerce")
    bad_salary = salary.le(0) | salary.isin([888888888, 999999999])
    replace_column("ConvertedCompYearly", salary.mask(bad_salary).astype("Float64"), "Convert numeric text; mask documented anomalies")

    if mask_suspicious_compensation:
        replace_column("Compensation", df["Compensation"].mask(df["Compensation"].eq(99999999999999)), "Optional exclusion of unverified sentinel-like compensation")

    for column in MULTI_COLUMNS:
        def normalize_tokens(value):
            if not isinstance(value, str):
                return value
            tokens = list(dict.fromkeys(token.strip() for token in value.split(";") if token.strip()))
            return ";".join(tokens) if tokens else pd.NA
        replace_column(column, df[column].map(normalize_tokens), "Trim and deduplicate exact selection tokens")

    return df, pd.DataFrame(log)


def show_survey_cleanup(raw):
    import streamlit as st
    from modules.data_cleaning import apply_change

    st.caption(
        "Survey-specific rules; general-purpose cleaning tools "
        "remain available for other datasets."
    )
    st.warning(
        "Applying this workflow starts with the raw survey and "
        "replaces any current manual working-data changes."
    )
    st.write(
        "Keep original IDs, normalize documented text and missing "
        "markers, convert valid numeric text, mask invalid age, "
        "experience and documented compensation values. Do not "
        "impute the remaining unanswered survey questions."
    )

    mask_comp = st.checkbox(
        "Also mask the unverified sentinel-like Compensation value "
        "(99,999,999,999,999)",
        value=False,
        key="survey_mask_comp"
    )

    if st.button("Preview survey cleanup", key="survey_preview_button"):
        try:
            result, log = clean_survey(raw, mask_comp)
            st.session_state.survey_preview = {
                "dataset_key": st.session_state.dataset_key,
                "policy": mask_comp,
                "result": result,
                "log": log
            }
        except Exception as error:
            st.error(f"Survey cleanup failed: {error}")

    preview = st.session_state.get("survey_preview")

    if (
        preview is None
        or preview["dataset_key"] != st.session_state.dataset_key
        or preview["policy"] != mask_comp
    ):
        st.info("Generate a preview before applying.")
        return

    result = preview["result"]
    log = preview["log"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows after", f"{len(result):,}")
    c2.metric("Rows removed", f"{len(raw) - len(result):,}")
    c3.metric("Extra duplicate rows", int(result.duplicated().sum()))

    st.dataframe(log, hide_index=True, width="stretch")
    st.caption(
        "ResponseId count means rows removed; other counts mean "
        "cells changed. Counts can overlap. Remaining missing "
        "values are intentionally preserved."
    )

    if st.button("Apply reviewed survey cleanup", key="survey_apply"):
        st.session_state.survey_log = {
            "dataset_key": st.session_state.dataset_key,
            "log": log.copy()
        }
        apply_change(result, "Apply reviewed survey cleanup")

    st.download_button(
        "Download reviewed survey preview (CSV)",
        data=result.to_csv(index=False).encode("utf-8-sig"),
        file_name="survey_cleaned_preview.csv",
        mime="text/csv",
        key="survey_clean_download"
    )
