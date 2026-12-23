import pandas as pd
import numpy as np

from io import BytesIO
from html import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    LongTable,
    TableStyle
)

from modules.data_quality import (
    quality_comparison,
    quality_profile
)

from modules.analytics import frequency_table, numeric_columns, statistics_table
from modules.column_roles import is_identifier
from modules.survey_analysis import survey_report_tables, working_reviewed
from modules.survey_cleaning import is_survey_dataset as is_survey_dataset_for_report


def excel_export(df):

    buffer = BytesIO()

    with pd.ExcelWriter(
        buffer, engine="openpyxl"
    ) as writer:

        df.to_excel(
            writer,
            index=False,
            sheet_name="Dataset"
        )

        # Export formula-like source values as literal text.
        for row in writer.sheets["Dataset"].iter_rows():

            for cell in row:

                if cell.data_type == "f":
                    cell.data_type = "s"

    return buffer.getvalue()


def report_tables(raw, working, state):

    tables = [
        (
            "Data Quality Comparison",
            quality_comparison(raw, working)
        ),
        (
            "Working Dataset Quality",
            quality_profile(working)
        )
    ]

    numeric = numeric_columns(working)

    if numeric:
        tables.append(("Numerical Statistics", statistics_table(working, numeric)))

    frequencies = []

    categorical = working.select_dtypes(
        include=["object", "string", "category", "bool"]
    )

    for column in categorical.columns:
        if is_identifier(column):
            continue

        result, denominator = frequency_table(
            working[column]
        )

        for _, row in result.head(5).iterrows():

            frequencies.append({
                "Column": column,
                "Stored Value": row["Category"],
                "Count": row["Count"],
                "Percentage": row["Percentage"],
                "Valid Responses": denominator
            })

    if frequencies:

        tables.append((
            "Top Stored Values",
            pd.DataFrame(frequencies)
        ))

    survey_log = state.get("survey_log")
    if survey_log and survey_log["dataset_key"] == state.get("dataset_key"):
        tables.append(("Last Survey Cleanup Rule History", survey_log["log"]))

    history = state.get("history", [])

    if history:

        tables.append((
            "Cleaning History",
            pd.DataFrame(history)
        ))

    if state.get("preprocessed_df") is not None:

        pre_history = state.get(
            "preprocess_history", []
        )

        if pre_history:

            tables.append((
                "Preprocessing History",
                pd.DataFrame(pre_history)
            ))

    if is_survey_dataset_for_report(raw):
        survey_tables = survey_report_tables(raw, working, working_reviewed(state))
        tables.extend(survey_tables)

    return tables


def create_html_report(tables, name):

    sections = []

    for title, table in tables:

        sections.append(
            f"<h2>{escape(title)}</h2>"
            + table.to_html(
                index=False,
                escape=True,
                border=0
            )
        )

    return f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
    <meta charset="UTF-8">
    <title>Data Analysis Report</title>
    <style>
        body {{
            font-family: Arial, sans-serif;
            margin: 40px;
            color: #172b4d;
        }}
        h1, h2 {{ color: #164e63; }}
        table {{
            border-collapse: collapse;
            width: 100%;
            margin-bottom: 32px;
        }}
        th, td {{
            padding: 10px;
            text-align: left;
            border: 1px solid #dce3e8;
        }}
        th {{
            background: #164e63;
            color: white;
        }}
        tr:nth-child(even) {{
            background: #f5f8fa;
        }}
    </style>
    </head>
    <body>
    <h1>Data Analysis Report</h1>
    <p>Dataset: {escape(name)}</p>
    <p>Working dataset snapshot. Possible missing markers
    and statistical outliers require review.</p>
    {''.join(sections)}
    </body>
    </html>
    """


def create_pdf_report(tables, name):

    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=landscape(A4),
        leftMargin=30,
        rightMargin=30,
        topMargin=30,
        bottomMargin=30
    )

    styles = getSampleStyleSheet()

    cell_style = ParagraphStyle(
        "ReportCell",
        fontName="Helvetica",
        fontSize=8,
        leading=10,
        splitLongWords=True
    )

    heading_style = ParagraphStyle(
        "ReportHeader",
        parent=cell_style,
        textColor=colors.white,
        fontName="Helvetica-Bold"
    )

    elements = [
        Paragraph(
            "Data Analysis Report",
            styles["Title"]
        ),
        Paragraph(
            escape(f"Dataset: {name}"),
            styles["Normal"]
        ),
        Paragraph(
            "Snapshot of the current working dataset. "
            "Possible markers and IQR flags require review.",
            styles["Normal"]
        ),
        Spacer(1, 16)
    ]

    for title, df in tables:

        if df.empty:
            continue

        elements.append(
            Paragraph(
                escape(title),
                styles["Heading2"]
            )
        )

        rows = [[
            Paragraph(
                escape(str(column)),
                heading_style
            )
            for column in df.columns
        ]]

        for record in df.itertuples(
            index=False, name=None
        ):

            values = []

            for value in record:

                text = "-" if pd.isna(value) else str(value)

                if len(text) > 180 and title != "Survey Questions and Answers":
                    text = text[:177] + "..."

                values.append(
                    Paragraph(
                        escape(text),
                        cell_style
                    )
                )

            rows.append(values)

        weights = (
            [0.5, 1.6, 3.3, 2.0]
            if title == "Survey Questions and Answers" and len(df.columns) == 4
            else [1.7] + [1.0] * (len(df.columns) - 1)
        )

        widths = [
            doc.width * weight / sum(weights)
            for weight in weights
        ]

        table = LongTable(
            rows,
            colWidths=widths,
            repeatRows=1
        )

        table.setStyle(TableStyle([
            (
                "BACKGROUND",
                (0, 0), (-1, 0),
                colors.HexColor("#164e63")
            ),
            (
                "ROWBACKGROUNDS",
                (0, 1), (-1, -1),
                [colors.white, colors.HexColor("#f1f5f9")]
            ),
            (
                "VALIGN",
                (0, 0), (-1, -1),
                "TOP"
            ),
            (
                "GRID",
                (0, 0), (-1, -1),
                0.3,
                colors.lightgrey
            ),
            (
                "TOPPADDING",
                (0, 0), (-1, -1),
                5
            ),
            (
                "BOTTOMPADDING",
                (0, 0), (-1, -1),
                5
            )
        ]))

        elements.extend([table, Spacer(1, 14)])

    doc.build(elements)

    return buffer.getvalue()


def show_export():

    import streamlit as st
    state = st.session_state

    st.header("Export & Download")

    raw = st.session_state.raw_df
    working = st.session_state.cleaned_df

    st.caption(
        "Exports represent the current dataset state. "
        "Review cleaning before treating results as final."
    )

    tabs = st.tabs([
        "Dataset Export",
        "Data Quality Report",
        "Analysis Reports",
        "Visualizations"
    ])

    with tabs[0]:

        versions = {
            "Raw Dataset": raw,
            "Working / Cleaned Dataset": working
        }

        processed = state.get(
            "preprocessed_df"
        )

        if processed is not None:
            versions["Preprocessed Dataset"] = processed

        version = st.selectbox(
            "Choose dataset to export",
            list(versions),
            index=1
        )

        df = versions[version]

        filename = (
            version.lower()
            .replace(" / ", "_")
            .replace(" ", "_")
        )

        c1, c2 = st.columns(2)

        c1.download_button(
            "Download CSV",
            data=df.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"{filename}.csv",
            mime="text/csv"
        )

        try:

            c2.download_button(
                "Download Excel",
                data=st.cache_data(show_spinner=False)(excel_export)(df),
                file_name=f"{filename}.xlsx",
                mime=(
                    "application/vnd.openxmlformats-"
                    "officedocument.spreadsheetml.sheet"
                )
            )

        except Exception as error:

            c2.warning(f"Excel export unavailable: {error}")

    with tabs[1]:

        st.subheader("Automatic Data Quality Report")

        st.dataframe(
            quality_comparison(raw, working),
            hide_index=True,
            width="stretch"
        )

        report = quality_profile(working)

        st.dataframe(
            report,
            hide_index=True,
            width="stretch"
        )

        st.caption(
            "IQR flags and possible markers are diagnostic "
            "indicators, not confirmed invalid values."
        )

        st.download_button(
            "Download Quality Comparison (CSV)",
            data=quality_comparison(raw, working).to_csv(index=False).encode("utf-8-sig"),
            file_name="data_quality_comparison.csv",
            mime="text/csv"
        )

        st.download_button(
            "Download Column Quality Report (CSV)",
            data=report.to_csv(index=False).encode("utf-8-sig"),
            file_name="data_quality_report.csv",
            mime="text/csv"
        )

    with tabs[2]:

        name = state.get("dataset_key")[1]

        tables = report_tables(raw, working, state)

        st.download_button(
            "Download HTML Analysis Report",
            data=create_html_report(tables, name).encode("utf-8"),
            file_name="analysis_report.html",
            mime="text/html"
        )

        try:

            pdf = st.cache_data(show_spinner=False)(create_pdf_report)(tables, name)

            st.download_button(
                "Download PDF Analysis Report",
                data=pdf,
                file_name="analysis_report.pdf",
                mime="application/pdf"
            )

        except Exception as error:
            st.warning(f"PDF generation failed: {error}")

        st.caption(
            "PDF tables may abbreviate long values. "
            "The HTML report preserves longer text."
        )

    with tabs[3]:

        last_chart = state.get("last_chart")

        if (
            last_chart
            and last_chart["dataset_key"]
            == state.get("dataset_key")
        ):

            st.download_button(
                "Download Last Interactive Chart",
                data=last_chart["html"],
                file_name=last_chart["name"],
                mime="text/html"
            )

        else:

            st.info(
                "Create a chart in the Visualization section first."
            )
