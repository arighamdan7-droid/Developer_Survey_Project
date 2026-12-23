import streamlit as st
import pandas as pd

from modules.operations import handle_missing, encode_columns, scale_columns

from modules.data_loader import display_safe
from modules.column_roles import analysis_columns, is_identifier
from modules.filters import numeric_columns


def save_preprocessing(result, operation, mappings=None):

    if result.empty:
        st.warning("This operation would remove all records.")
        return

    st.session_state.preprocessed_df = result.copy(deep=True)

    st.session_state.preprocess_history.append({
        "Operation": operation,
        "Rows": result.shape[0],
        "Columns": result.shape[1],
        "Missing Cells": int(result.isna().sum().sum())
    })

    if mappings:
        st.session_state.encoding_mappings.extend(mappings)

    st.session_state.preprocessing_message = operation
    st.rerun()


def missing_preprocessing(df):

    st.subheader("Missing Data Handling")

    eligible = analysis_columns(df)
    if not eligible:
        st.info("No non-identifier columns available.")
        return
    column = st.selectbox(
        "Column to process",
        eligible,
        key="pre_missing_column"
    )

    missing = int(df[column].isna().sum())

    st.metric("Missing Values", missing)

    strategies = [
        "Mode",
        "Constant",
        "Drop rows"
    ]

    if (
        pd.api.types.is_numeric_dtype(df[column])
        and not pd.api.types.is_bool_dtype(df[column])
    ):

        strategies.extend(["Mean", "Median"])

    strategy = st.selectbox(
        "Missing value strategy",
        strategies,
        key="pre_missing_strategy"
    )

    constant = None

    if strategy == "Constant":
        constant = st.text_input(
            "Replacement value",
            key="pre_constant"
        )

    if st.button(
        "Apply missing data handling",
        disabled=missing == 0
    ):

        try:

            result = handle_missing(df, column, strategy, constant)

            save_preprocessing(
                result,
                f"{strategy} missing values: {column}"
            )

        except Exception as error:
            st.error(str(error))


def encoding_section(df):

    st.subheader("Categorical Encoding")

    columns = df.select_dtypes(
        include=["object", "string", "category", "bool"]
    ).columns.tolist()

    columns = [c for c in columns if not is_identifier(c)]
    if not columns:
        st.info("No categorical columns available.")
        return

    selected = st.multiselect(
        "Columns to encode",
        columns,
        key="encoding_columns"
    )

    method = st.radio(
        "Encoding method",
        ["Label Encoding", "One-Hot Encoding"],
        horizontal=True
    )

    st.caption(
        "Avoid encoding identifiers. Existing missing values "
        "remain missing. Label codes do not imply a rank."
    )

    for column in selected:

        st.write(
            f"{column}: {df[column].nunique():,} unique values"
        )

    if st.button(
        "Apply encoding",
        disabled=not selected
    ):

        try:

            result, mappings = encode_columns(df, selected, method)

            save_preprocessing(
                result,
                f"{method}: {', '.join(map(str, selected))}",
                mappings
            )

        except Exception as error:
            st.error(f"Encoding failed: {error}")


def scaling_section(df):

    st.subheader("Feature Scaling")

    numbers = numeric_columns(df)

    if not numbers:
        st.info("No numerical columns available.")
        return

    selected = st.multiselect(
        "Numerical columns to scale",
        numbers,
        key="scaling_columns"
    )

    method = st.radio(
        "Scaling method",
        ["StandardScaler", "MinMaxScaler"],
        horizontal=True
    )

    st.caption(
        "Select meaningful numerical measurements, "
        "not identifiers or arbitrary category codes."
    )

    if st.button(
        "Apply scaling",
        disabled=not selected
    ):

        try:

            result = scale_columns(df, selected, method)

            save_preprocessing(
                result,
                f"{method}: {', '.join(map(str, selected))}"
            )

        except Exception as error:
            st.error(f"Scaling failed: {error}")


def show_preprocessing():

    st.header("Data Preprocessing")

    if st.session_state.get("preprocessed_df") is None:

        df = st.session_state.cleaned_df.copy(deep=True)

        st.session_state.preprocess_history = []
        st.session_state.encoding_mappings = []

    else:

        df = st.session_state.preprocessed_df

    message = st.session_state.pop(
        "preprocessing_message", None
    )

    if message:
        st.success(message)

    st.caption(
        "Preprocessing uses a separate dataset version."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Rows", f"{len(df):,}")
    c2.metric("Features", df.shape[1])
    c3.metric(
        "Missing Cells",
        f"{int(df.isna().sum().sum()):,}"
    )

    sections = st.tabs([
        "Missing Data",
        "Encoding",
        "Scaling",
        "Results & History"
    ])

    with sections[0]:
        missing_preprocessing(df)

    with sections[1]:
        encoding_section(df)

    with sections[2]:
        scaling_section(df)

    with sections[3]:

        st.subheader("Dataset Preview")

        st.dataframe(
            display_safe(df.head(20)),
            width="stretch"
        )

        st.subheader("Encoding Mappings")

        if st.session_state.encoding_mappings:

            st.dataframe(
                pd.DataFrame(
                    st.session_state.encoding_mappings
                ),
                hide_index=True,
                width="stretch"
            )

        else:
            st.info("No encoding operations applied.")

        st.subheader("Preprocessing History")

        if st.session_state.preprocess_history:

            st.dataframe(
                pd.DataFrame(
                    st.session_state.preprocess_history
                ),
                hide_index=True,
                width="stretch"
            )

        else:
            st.info("No preprocessing operations applied.")

        if st.button("Reset preprocessing"):

            st.session_state.preprocessed_df = None
            st.session_state.preprocess_history = []
            st.session_state.encoding_mappings = []

            st.rerun()
