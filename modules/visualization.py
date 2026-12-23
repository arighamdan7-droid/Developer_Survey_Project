import streamlit as st
import pandas as pd
import plotly.express as px

from modules.filters import (
    filtered_dataset,
    numeric_columns,
    numeric_values
)

from modules.analytics import frequency_table, group_table
from modules.column_roles import chart_category_columns, analysis_columns


def show_visualization():

    st.header("Data Visualization")

    df = filtered_dataset("visualization")

    if df.empty:
        st.warning("No records match the selected filters.")
        return

    numbers = numeric_columns(df)

    chart = st.selectbox(
        "Chart Type",
        [
            "Histogram",
            "Bar Chart",
            "Pie Chart",
            "Box Plot",
            "Scatter Plot",
            "Line Chart",
            "Correlation Heatmap"
        ]
    )

    fig = None

    try:

        if chart == "Histogram":

            if not numbers:
                st.info("A numerical column is required.")
                return

            column = st.selectbox("Numerical column", numbers)

            bins = st.slider(
                "Number of bins", 5, 100, 30
            )

            values = numeric_values(df[column]).dropna()

            if values.empty:
                st.info("No finite numerical values to plot.")
                return

            fig = px.histogram(
                x=values,
                nbins=bins,
                labels={"x": column},
                title=f"Distribution of {column}"
            )

        elif chart in ["Bar Chart", "Pie Chart"]:

            categories = chart_category_columns(df)
            if not categories:
                st.info("No suitable category columns found.")
                return
            column = st.selectbox(
                "Category column",
                categories
            )

            top = st.slider(
                "Maximum categories",
                3, 30, 10
            )

            aggregation = "Count"

            if chart == "Bar Chart" and any(c != column for c in numbers):

                aggregation = st.selectbox(
                    "Aggregation",
                    ["Count", "Mean", "Median", "Sum"],
                    key="chart_aggregation"
                )

            if aggregation == "Count":

                multi = st.checkbox(
                    "Split multiple choices by semicolon",
                    key="chart_multi"
                )

                result, denominator = frequency_table(
                    df[column], multi
                )

                if result.empty:
                    st.info("No valid responses to plot.")
                    return

                st.caption(
                    f"Non-missing responses: {denominator:,}"
                )

                if chart == "Pie Chart" and len(result) > 30:
                    st.warning("Too many categories for a readable pie. Filter the data or use a Bar Chart.")
                    return

                visible = result.head(top).copy()

                if chart == "Bar Chart":

                    fig = px.bar(
                        visible,
                        x="Count",
                        y="Category",
                        orientation="h",
                        title=f"Top categories: {column}",
                        hover_data=["Percentage"]
                    )

                    fig.update_layout(
                        yaxis={"autorange": "reversed"}
                    )

                else:

                    remainder = int(
                        result.iloc[top:]["Count"].sum()
                    )

                    if remainder:

                        label = "Other categories (combined)"

                        while label in result["Category"].values:
                            label += "*"

                        visible = pd.concat([
                            visible,
                            pd.DataFrame({
                                "Category": [label],
                                "Count": [remainder]
                            })
                        ], ignore_index=True)

                    fig = px.pie(
                        visible,
                        names="Category",
                        values="Count",
                        title=f"Category shares: {column}"
                    )

                    if multi:
                        st.caption(
                            "Pie shares represent selections, "
                            "not percentages of respondents."
                        )

            else:

                metric = st.selectbox(
                    "Numerical measurement",
                    [c for c in numbers if c != column]
                )

                result = group_table(
                    df, column, metric, aggregation
                )

                result = (
                    result.dropna(subset=["Value"])
                    .sort_values("Value", ascending=False)
                    .head(top)
                )

                result["Group"] = result["Group"].fillna(
                    "[Missing]"
                )

                fig = px.bar(
                    result,
                    x="Value",
                    y="Group",
                    orientation="h",
                    title=f"{aggregation} of {metric} by {column}"
                )

                fig.update_layout(
                    yaxis={"autorange": "reversed"}
                )

        elif chart == "Box Plot":

            if not numbers:
                st.info("A numerical column is required.")
                return

            column = st.selectbox("Measurement", numbers)

            group = st.selectbox(
                "Optional grouping column",
                [None] + [
                    c for c in analysis_columns(df) if c != column
                ],
                format_func=lambda value: (
                    "No grouping" if value is None else str(value)
                )
            )

            plot_data = pd.DataFrame({
                "Value": numeric_values(df[column])
            })

            if group is not None:

                plot_data["Group"] = df[group].astype("string")

                if plot_data["Group"].nunique() > 30:
                    st.warning(
                        "Choose a grouping column with "
                        "30 categories or fewer, or use filters."
                    )
                    return

                fig = px.box(
                    plot_data.dropna(),
                    x="Group",
                    y="Value",
                    labels={"Value": column, "Group": group},
                    title=f"{column} by {group}"
                )

            else:

                fig = px.box(
                    plot_data.dropna(),
                    y="Value",
                    labels={"Value": column},
                    title=f"Box Plot: {column}"
                )

        elif chart == "Scatter Plot":

            if len(numbers) < 2:
                st.info(
                    "Two numerical columns are required."
                )
                return

            x = st.selectbox("X-axis", numbers)

            y = st.selectbox(
                "Y-axis",
                [column for column in numbers if column != x]
            )

            plot_data = pd.DataFrame({
                "X": numeric_values(df[x]),
                "Y": numeric_values(df[y])
            }).dropna()

            fig = px.scatter(
                plot_data,
                x="X",
                y="Y",
                opacity=0.65,
                labels={"X": x, "Y": y},
                title=f"{x} vs {y}"
            )

        elif chart == "Line Chart":

            dates = df.select_dtypes(
                include=["datetime"]
            ).columns.tolist()

            if not numbers or len(numbers + dates) < 2:

                st.info(
                    "Select numerical or datetime data "
                    "with a meaningful ordering."
                )
                return

            x = st.selectbox(
                "Ordered X-axis",
                numbers + dates
            )

            available = [
                column for column in numbers if column != x
            ]

            if not available:
                st.info("Choose another X-axis.")
                return

            y = st.selectbox("Y-axis measurement", available)

            method = st.selectbox(
                "Aggregation for repeated X values",
                ["Mean", "Median", "Sum"]
            )

            plot_data = pd.DataFrame({
                "X": (
                    df[x] if x in dates
                    else numeric_values(df[x])
                ),
                "Y": numeric_values(df[y])
            }).dropna()

            plot_data = (
                plot_data.groupby("X", as_index=False)["Y"]
                .agg(method.lower())
                .sort_values("X")
            )

            fig = px.line(
                plot_data,
                x="X",
                y="Y",
                markers=True,
                labels={"X": x, "Y": y},
                title=f"{method} of {y} by {x}"
            )

        elif chart == "Correlation Heatmap":

            if len(numbers) < 2:
                st.info("Two numerical columns are required.")
                return

            selected = st.multiselect(
                "Correlation columns",
                numbers,
                default=numbers[:8],
                key="heatmap_columns"
            )

            method = st.selectbox(
                "Correlation method",
                ["pearson", "spearman"]
            )

            if len(selected) < 2:
                st.info("Select at least two columns.")
                return

            matrix = df[selected].apply(
                numeric_values
            ).corr(
                method=method,
                min_periods=2
            )

            fig = px.imshow(
                matrix,
                zmin=-1,
                zmax=1,
                text_auto=".2f",
                aspect="auto",
                color_continuous_scale="RdBu_r",
                title=f"{method.title()} Correlation"
            )

        if fig is not None:

            fig.update_layout(
                template="plotly_white",
                colorway=["#0e7490", "#f59e0b", "#14b8a6", "#64748b", "#6366f1", "#ec4899", "#84cc16", "#8b5cf6", "#b45309", "#1e40af"],
                margin=dict(l=30, r=30, t=65, b=30)
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

            html = fig.to_html(
                full_html=True,
                include_plotlyjs=True
            )

            filename = (
                chart.lower().replace(" ", "_") + ".html"
            )

            st.session_state.last_chart = {
                "dataset_key": st.session_state.dataset_key,
                "name": filename,
                "html": html
            }

            st.download_button(
                "Download Interactive Chart",
                data=html,
                file_name=filename,
                mime="text/html"
            )

    except Exception as error:
        st.error(f"Unable to create chart: {error}")
