import streamlit as st
import pandas as pd


from modules.analytics import numeric_columns, numeric_values


def filtered_dataset(prefix):

    source = st.radio(
        "Dataset version",
        ["Working Dataset", "Raw Dataset"],
        horizontal=True,
        key=f"{prefix}_source"
    )

    df = (
        st.session_state.cleaned_df
        if source == "Working Dataset"
        else st.session_state.raw_df
    )

    mask = pd.Series(True, index=df.index)

    with st.expander("Interactive Filters"):

        selected = st.multiselect(
            "Filter columns",
            df.columns,
            key=f"{prefix}_filters"
        )

        st.caption("Selected filters are combined using AND.")

        for column in selected:

            i = f"{source}_{column}"

            st.write(f"**{column}**")

            series = df[column]

            include_missing = st.checkbox(
                "Include missing values",
                key=f"{prefix}_missing_{i}"
            )

            if column in numeric_columns(df):

                values = numeric_values(series)
                valid = values.dropna()

                if valid.empty:
                    st.info("No valid numerical values.")
                    continue

                c1, c2 = st.columns(2)

                low = c1.number_input(
                    "Minimum",
                    value=float(valid.min()),
                    key=f"{prefix}_low_{i}"
                )

                high = c2.number_input(
                    "Maximum",
                    value=float(valid.max()),
                    key=f"{prefix}_high_{i}"
                )

                if low > high:
                    st.warning("Minimum cannot exceed maximum.")
                condition = values.between(low, high)

            else:

                text = series.astype("string")
                options = sorted(text.dropna().unique().tolist())

                if len(options) <= 200:

                    chosen = st.multiselect(
                        "Allowed values",
                        options,
                        key=f"{prefix}_values_{i}"
                    )

                    condition = (
                        text.isin(chosen)
                        if chosen
                        else text.notna()
                    )

                else:

                    query = st.text_input(
                        "Contains text",
                        key=f"{prefix}_query_{i}"
                    )

                    condition = text.str.contains(
                        query,
                        case=False,
                        regex=False,
                        na=False
                    )

            if include_missing:
                condition = condition | series.isna()

            mask = mask & condition.fillna(False)

    result = df.loc[mask].copy()

    st.caption(
        f"Showing {len(result):,} of {len(df):,} records."
    )

    return result
