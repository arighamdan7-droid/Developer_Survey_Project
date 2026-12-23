import hashlib
import streamlit as st
from modules.data_quality import dataset_metrics

from modules.data_loader import (
    get_excel_sheets,
    load_dataset,
    display_safe
)

from modules.data_explorer import show_data_explorer
from modules.data_cleaning import show_data_cleaning
from modules.eda import show_eda
from modules.visualization import show_visualization
from modules.preprocessing import show_preprocessing
from modules.export import show_export


st.set_page_config(
    page_title="Data Analysis Studio",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


st.sidebar.title("Data Analysis Studio")
st.sidebar.caption("Explore, clean, analyze and export datasets.")

st.sidebar.subheader("Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload a CSV or Excel file",
    type=["csv", "xlsx"]
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Data Explorer",
        "Data Cleaning",
        "EDA",
        "Visualization",
        "Data Preprocessing",
        "Export & Download"
    ]
)


if uploaded_file is None:

    for key in [
        "dataset_key",
        "raw_df",
        "cleaned_df",
        "preprocessed_df",
        "history", "preprocess_history", "encoding_mappings",
        "last_chart", "survey_preview", "survey_log", "cleaning_notice",
        "preprocessing_message"
    ]:
        st.session_state.pop(key, None)

    st.title("Data Analysis Studio")
    st.write("Upload a dataset to start exploring your data.")
    st.info("Supported formats: CSV and XLSX.")
    st.stop()


file_bytes = uploaded_file.getvalue()

file_hash = hashlib.sha256(file_bytes).hexdigest()

sheet_name = None
separator = ","
encoding = "utf-8-sig"


try:

    if uploaded_file.name.lower().endswith(".xlsx"):

        sheets = st.cache_data(show_spinner=False)(get_excel_sheets)(file_bytes)

        sheet_name = st.sidebar.selectbox(
            "Select Excel Sheet",
            sheets,
            key=f"sheet_{file_hash}"
        )

    else:

        separator = st.sidebar.selectbox(
            "CSV Separator",
            [",", ";", "\t", "|"]
        )

        encoding = st.sidebar.selectbox(
            "File Encoding",
            ["utf-8-sig", "utf-8", "cp1252", "latin1"]
        )

    dataset_key = (
        file_hash,
        uploaded_file.name,
        sheet_name,
        separator,
        encoding
    )

    if st.session_state.get("dataset_key") != dataset_key:

        df = load_dataset(
            file_bytes,
            uploaded_file.name,
            sheet_name,
            separator,
            encoding
        )

        st.session_state.raw_df = df.copy(deep=True)
        st.session_state.cleaned_df = df.copy(deep=True)
        st.session_state.preprocessed_df = None
        for key in ("last_chart", "survey_preview", "survey_log", "preprocess_history",
                    "encoding_mappings", "cleaning_notice", "preprocessing_message"):
            st.session_state.pop(key, None)
        st.session_state.history = []
        st.session_state.dataset_key = dataset_key

except Exception as error:

    st.error(f"Unable to load dataset: {error}")
    st.stop()


df = st.session_state.raw_df

st.sidebar.success("Dataset loaded successfully.")

st.sidebar.caption(
    "Changing the file or sheet resets the working dataset."
)


if page == "Dashboard":

    st.title("Dashboard")
    st.caption(f"{uploaded_file.name}" + (f"  |  {sheet_name}" if sheet_name else ""))
    version = st.radio("Dataset version", ["Raw Dataset", "Working Dataset"], horizontal=True, key="dashboard_source")
    current = df if version == "Raw Dataset" else st.session_state.cleaned_df
    metrics = dataset_metrics(current)
    raw_metrics = dataset_metrics(df)

    c1, c2, c3, c4 = st.columns(4)
    def metric(container, label, value, raw_value=None):
        difference = value - raw_value if version == "Working Dataset" and raw_value is not None else None
        container.metric(label, f"{value:,}", delta=difference,
                         delta_color="inverse" if label in ("Missing Cells", "Duplicate Rows") else "off",
                         border=True)

    metric(c1, "Total Rows", metrics["Rows"], raw_metrics["Rows"])
    metric(c2, "Total Columns", metrics["Columns"], raw_metrics["Columns"])
    metric(c3, "Missing Cells", metrics["Missing Cells"], raw_metrics["Missing Cells"])
    metric(c4, "Duplicate Rows", metrics["Extra Duplicate Rows"], raw_metrics["Extra Duplicate Rows"])

    overview, missing_panel = st.columns([1, 2])
    with overview:
        st.subheader("Data completeness")
        st.metric("Non-missing cells", f'{metrics["Completeness (%)"]:.2f}%')
        st.progress(metrics["Completeness (%)"] / 100)
        st.caption("Missing cells are not necessarily data errors.")
        st.write(f"Cleaning operations: **{len(st.session_state.history)}**")
        if st.session_state.get("preprocessed_df") is not None:
            st.write("Preprocessed version available.")
    with missing_panel:
        st.subheader("Columns with the most missing values")
        missing = current.isna().sum().sort_values(ascending=False)
        missing = missing[missing > 0].head(8)
        if missing.empty:
            st.success("No missing cells in this version.")
        else:
            st.bar_chart(missing, horizontal=True, color="#0e7490")
    st.subheader("Dataset preview")
    st.dataframe(display_safe(current.head(10)), hide_index=True, width="stretch")

elif page == "Data Explorer":

    source = st.radio(
        "Dataset version",
        ["Raw Dataset", "Working Dataset"],
        horizontal=True
    )

    selected_df = (
        st.session_state.raw_df
        if source == "Raw Dataset"
        else st.session_state.cleaned_df
    )

    show_data_explorer(selected_df)


elif page == "Data Cleaning":

    show_data_cleaning()


elif page == "EDA":

    show_eda()


elif page == "Visualization":

    show_visualization()


elif page == "Data Preprocessing":

    show_preprocessing()


elif page == "Export & Download":

    show_export()

