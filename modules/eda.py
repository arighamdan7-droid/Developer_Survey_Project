import streamlit as st
import pandas as pd
import plotly.express as px

from modules.data_loader import display_safe
from modules.column_roles import analysis_columns
from modules.survey_cleaning import is_survey_dataset
from modules.survey_analysis import show_survey_answers
from modules.filters import (
    filtered_dataset,
    numeric_columns,
    numeric_values
)


from modules.analytics import frequency_table, group_table, statistics_table


def descriptive_statistics(df):

    columns = numeric_columns(df)

    if not columns:
        st.info("No numerical columns detected.")
        return

    selected = st.multiselect(
        "Select numerical columns",
        columns,
        default=columns,
        key="eda_statistics_columns"
    )

    if selected:
        st.dataframe(statistics_table(df, selected), hide_index=True, width="stretch")

    st.caption(
        "Sample standard deviation is used. "
        "Missing and non-finite values are excluded."
    )


def frequency_analysis(df):

    eligible = analysis_columns(df)
    if not eligible:
        st.info("No analytical columns available.")
        return
    column = st.selectbox(
        "Frequency column",
        eligible,
        key="eda_freq_column"
    )

    multi = st.checkbox(
        "Split multiple choices by semicolon",
        key="eda_freq_multi"
    )

    result, denominator = frequency_table(df[column], multi)

    st.metric("Non-missing responses", denominator)

    st.dataframe(
        result,
        hide_index=True,
        width="stretch"
    )

    if multi:
        st.caption(
            "Percentages represent respondents. "
            "Their total may exceed 100%."
        )

    if not result.empty:

        fig = px.bar(
            result.head(15),
            x="Count",
            y="Category",
            orientation="h",
            title=f"Top responses: {column}"
        )

        fig.update_layout(
            template="plotly_white",
            yaxis={"autorange": "reversed"}
        )

        st.plotly_chart(fig, width="stretch")


def group_analysis(df):

    eligible = analysis_columns(df)
    if not eligible:
        st.info("No analytical columns available.")
        return
    group = st.selectbox(
        "Group by column",
        eligible,
        key="eda_group"
    )

    numbers = [
        column for column in numeric_columns(df)
        if column != group
    ]

    metric = st.selectbox(
        "Measurement",
        [None] + numbers,
        format_func=lambda value: (
            "Count rows" if value is None else str(value)
        )
    )

    aggregation = "Mean"

    if metric is not None:

        aggregation = st.selectbox(
            "Aggregation",
            [
                "Mean", "Median", "Sum", "Min",
                "Max", "Count", "Std"
            ],
            key="eda_aggregation"
        )

    result = group_table(
        df, group, metric, aggregation
    )

    result = result.sort_values(
        "Value", ascending=False
    )

    st.dataframe(
        display_safe(result),
        hide_index=True,
        width="stretch"
    )

    st.caption(
        "Missing measurement values are excluded "
        "from numerical aggregations."
    )


def relationship_analysis(df):

    numbers = numeric_columns(df)

    st.subheader("Correlation Analysis")

    if len(numbers) >= 2:

        selected = st.multiselect(
            "Select columns for correlation",
            numbers,
            default=numbers[:8],
            key="eda_correlation_columns"
        )

        method = st.selectbox(
            "Correlation method",
            ["pearson", "spearman"],
            key="eda_correlation_method"
        )

        if len(selected) >= 2:

            matrix = df[selected].apply(numeric_values)

            correlation = matrix.corr(
                method=method,
                min_periods=2
            )

            st.dataframe(
                correlation.round(3),
                width="stretch"
            )

            fig = px.imshow(
                correlation,
                zmin=-1,
                zmax=1,
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                aspect="auto"
            )

            st.plotly_chart(fig, width="stretch")

            valid = matrix.notna().astype(int)

            st.write("Pairwise valid observations")

            st.dataframe(
                valid.T.dot(valid),
                width="stretch"
            )

    else:

        st.info(
            "At least two numerical columns are needed."
        )

    st.caption(
        "Correlation does not imply causation. "
        "Avoid including identifiers."
    )

    st.divider()
    st.subheader("Cross-Tabulation")

    eligible = analysis_columns(df)
    if len(eligible) < 2:
        st.info("At least two columns are required.")
        return

    x = st.selectbox(
        "First column",
        eligible,
        key="cross_x"
    )

    y = st.selectbox(
        "Second column",
        [column for column in eligible if column != x],
        key="cross_y"
    )

    if df[x].nunique() > 100 or df[y].nunique() > 100:

        st.warning(
            "Choose columns with fewer unique categories."
        )

    else:

        pair = df[[x, y]].dropna()

        cross = pd.crosstab(
            pair[x].astype("string"),
            pair[y].astype("string")
        )

        st.dataframe(cross, width="stretch")

        st.caption(
            f"Valid paired responses: {len(pair):,}."
        )


def show_eda():

    st.header("Exploratory Data Analysis")

    df = filtered_dataset("eda")
    survey = is_survey_dataset(st.session_state.raw_df)

    if df.empty:
        st.warning("No records match the selected filters.")
        if survey:
            show_survey_answers()
        return

    titles = [
        "Descriptive Statistics",
        "Frequency Distribution",
        "Group-by & Aggregation",
        "Relationships"
    ]
    if survey:
        titles.append("Survey Questions")

    tabs = st.tabs(titles)

    with tabs[0]:
        descriptive_statistics(df)

    with tabs[1]:
        frequency_analysis(df)

    with tabs[2]:
        group_analysis(df)

    with tabs[3]:
        relationship_analysis(df)

    if survey:
        with tabs[4]:
            show_survey_answers()
