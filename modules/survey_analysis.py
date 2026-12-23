"""Survey-specific, reproducible answers. General EDA remains dataset-agnostic."""
from collections import Counter
import numpy as np
import pandas as pd
from modules.survey_cleaning import (
    AGE_GROUPS, AGE_UPPER, MARKERS, is_survey_dataset, normalize_id
)

QUESTIONS = [
    "How many survey responses and columns are available after loading the dataset?",
    "Which columns contain missing values, and what is the missing-value percentage for each?",
    "Are there exact duplicate records or near-duplicate records?",
    "Which columns have inconsistent text formatting (case or extra spaces)?",
    "Are there invalid or implausible values in Age, WorkExp, YearsCode, or ConvertedCompYearly?",
    "What are the most common age groups and countries among respondents?",
    "What education levels and employment statuses are most common?",
    "Which professional roles and industries are most represented?",
    "How is professional work experience distributed? How does it compare with coding experience?",
    "What organization sizes are represented, and which size category is most common?",
    "What is the overall distribution of job satisfaction?",
    "What are the median and mean annual converted compensation values?",
    "Does annual converted compensation vary by country, role, or work experience?",
    "Which programming languages are most commonly used, and which are most desired?",
    "Which databases, cloud platforms, web frameworks, and IDEs are most frequently used?",
    "What AI tool usage/selection responses are most common?",
    "How frequently do respondents report daily AI use?",
    "What is the distribution of sentiment toward AI and trust in AI?",
    "What AI tools or use cases are currently used at work most often?",
    "Is job satisfaction associated with work experience, employment status, or country?",
    "How does AI trust or sentiment differ across employment status or professional roles?",
    "What are the three most important insights from the cleaned dataset?"
]

def num(series):
    return pd.to_numeric(series, errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    )

def fmt(value, digits=2):
    return "N/A" if pd.isna(value) else f"{value:,.{digits}f}"

def frequency(series, multi=False):
    values = series.dropna().astype(str)
    values = values[values.str.strip().ne("")]
    if multi:
        responses = [
            list(dict.fromkeys(token.strip() for token in v.split(";") if token.strip()))
            for v in values
        ]
        responses = [row for row in responses if row]
        n = len(responses)
        counts = Counter(token for row in responses for token in row)
    else:
        n = len(values)
        counts = Counter(values)
    rows = [
        {"Response": key, "Count": count,
         "% of answering respondents": round(count / n * 100, 2),
         "Answering N": n}
        for key, count in counts.most_common()
    ]
    return pd.DataFrame(rows, columns=[
        "Response", "Count", "% of answering respondents", "Answering N"
    ]), n

def leading(table, n):
    if table.empty:
        return "no non-missing responses"
    first = table.iloc[0]
    return (
        f"{first['Response']} ({int(first['Count']):,}/{n:,}; "
        f"{first['% of answering respondents']:.2f}%)"
    )

def distribution(df, columns, multi=False):
    output = []
    summaries = []
    for column in columns:
        table, n = frequency(df[column], multi)
        output.append((column, table))
        summaries.append(f"{column}: {leading(table, n)}")
    return "; ".join(summaries) + ".", output

def duplicate_audit(raw):
    ids = raw["ResponseId"].astype("string")
    base = normalize_id(raw["ResponseId"])
    suffix = ids.str.endswith("_DUP").fillna(False)
    repeated = ids.notna() & ids.duplicated()
    base_extra = base.notna() & base.duplicated()
    conflicting = 0
    primary = {}
    payload = [c for c in raw.columns if c != "ResponseId"]
    for pos in range(len(raw)):
        key = base.iloc[pos]
        if pd.isna(key):
            continue
        if key not in primary:
            primary[key] = pos
        else:
            first = raw.iloc[primary[key]]
            row = raw.iloc[pos]
            differs = False
            for column in payload:
                a, b = first[column], row[column]
                if pd.isna(a) and pd.isna(b):
                    continue
                if pd.isna(a) or pd.isna(b) or a != b:
                    differs = True
                    break
            conflicting += int(differs)
    rows = [
        ("Exact extra duplicate rows", int(raw.duplicated().sum())),
        ("Repeated raw IDs (extra rows)", int(repeated.sum())),
        ("IDs with _DUP suffix", int(suffix.sum())),
        ("Extra records after normalizing base ID", int(base_extra.sum())),
        ("Base-ID extra records with differing payload", conflicting),
        ("Extra equal-payload rows ignoring ID (candidates only)", int(raw[payload].duplicated().sum())),
        ("Distinct non-missing base IDs", int(base.nunique()))
    ]
    return pd.DataFrame(rows, columns=["Check", "Count"])

def formatting_audit(raw):
    rows = []
    for column in raw.columns:
        strings = [v for v in raw[column] if isinstance(v, str)]
        groups = {}
        for value in strings:
            groups.setdefault(value.strip().casefold(), Counter())[value] += 1
        whitespace = sum(v != v.strip() for v in strings)
        variants = sum(len(g) > 1 for g in groups.values())
        minority = sum(sum(g.values()) - g.most_common(1)[0][1] for g in groups.values())
        if whitespace or variants:
            rows.append({
                "Column": column, "Whitespace rows": whitespace,
                "Variant groups": variants,
                "Rows outside most frequent raw spelling": minority
            })
    return pd.DataFrame(rows, columns=[
        "Column", "Whitespace rows", "Variant groups",
        "Rows outside most frequent raw spelling"
    ])

def anomaly_audit(raw):
    rows = []
    age_upper = raw["Age"].map(
        lambda x: 44 if str(x).strip() == "42" else AGE_UPPER.get(str(x).strip(), np.nan)
    )
    for column in ["Age", "WorkExp", "YearsCode", "ConvertedCompYearly"]:
        series = raw[column]
        numbers = num(series)
        issues = Counter()
        for position, original in enumerate(series):
            if pd.isna(original):
                continue
            text = str(original).strip()
            value = numbers.iloc[position]
            if column == "Age":
                if text in AGE_GROUPS:
                    continue
                issue = (
                    "Numeric age convertible to 35-44"
                    if text == "42" else "Marker/invalid age group"
                )
            elif text.casefold() in MARKERS:
                issue = "Missing marker"
            elif pd.isna(value):
                issue = (
                    "Numeric text: convertible to 50"
                    if column == "YearsCode" and text.casefold() == "fifty years"
                    else "Non-numeric value to review"
                )
            elif column in ["WorkExp", "YearsCode"]:
                upper = age_upper.iloc[position]
                if value < 0:
                    issue = "Negative duration"
                elif value > 80:
                    issue = "Above provisional 80-year ceiling"
                elif pd.notna(upper) and value > upper:
                    issue = "Duration exceeds age-group upper bound"
                elif isinstance(original, str):
                    issue = "Numeric text convertible"
                else:
                    continue
            else:
                if value <= 0:
                    issue = "Documented nonpositive anomaly"
                elif value in [888888888, 999999999]:
                    issue = "Documented extreme injected value"
                elif isinstance(original, str):
                    issue = "Numeric text convertible"
                else:
                    continue
            issues[(repr(original), issue)] += 1
        for (value, reason), count in issues.items():
            rows.append({"Column": column, "Raw value": value,
                         "Observation": reason, "Count": count})
    return pd.DataFrame(rows, columns=["Column","Raw value","Observation","Count"])

BANDS = ["0-4", "5-9", "10-19", "20-29", "30-39", "40+"]
def years_band(series):
    return pd.cut(num(series), bins=[-0.00001, 4, 9, 19, 29, 39, np.inf],
                  labels=BANDS, include_lowest=True)

def group_summary(groups, values):
    data = pd.DataFrame({"Group": groups.astype("string"), "Value": num(values)}).dropna()
    if data.empty:
        return pd.DataFrame(columns=["Group", "N", "Mean", "Median"])
    output = data.groupby("Group", sort=False)["Value"].agg(
        N="count", Mean="mean", Median="median"
    ).reset_index()
    return output.sort_values("N", ascending=False).round(2)

def range_summary(table, name):
    eligible = table[table["N"] >= 20]
    if len(eligible) < 2:
        return f"{name}: insufficient groups with N >= 20"
    high = eligible.loc[eligible["Median"].idxmax()]
    low = eligible.loc[eligible["Median"].idxmin()]
    return (
        f"{name}: median ranges {fmt(low['Median'])} ({low['Group']}, n={int(low['N'])}) "
        f"to {fmt(high['Median'])} ({high['Group']}, n={int(high['N'])})"
    )

def response_groups(groups, responses):
    data = pd.DataFrame({
        "Group": groups.astype("string"),
        "Response": responses.astype("string")
    }).dropna()
    data = data[data["Response"].str.strip().ne("")]
    totals = data["Group"].value_counts()
    top = totals[totals >= 20].head(6)
    selected = data[data["Group"].isin(top.index)]
    if selected.empty:
        return pd.DataFrame(columns=["Group","Response","Count","Group N","Within-group %"])
    table = selected.groupby(["Group","Response"], sort=False).size().rename("Count").reset_index()
    table["Group N"] = table["Group"].map(totals).astype(int)
    table["Within-group %"] = (table["Count"]/table["Group N"]*100).round(2)
    return table.sort_values(["Group N","Group","Count"], ascending=[False,True,False])

def response_contrast(table):
    if table.empty:
        return "insufficient paired responses"
    totals = table.groupby("Group", sort=False)["Group N"].first()
    common = table.groupby("Response")["Count"].sum().idxmax()
    counts = table.loc[table["Response"].eq(common)].set_index("Group")["Count"]
    percent = counts.reindex(totals.index, fill_value=0) / totals * 100
    low, high = percent.idxmin(), percent.idxmax()
    return (
        f"'{common}' ranges from {percent.loc[low]:.1f}% "
        f"({low}, n={int(totals.loc[low])}) to {percent.loc[high]:.1f}% "
        f"({high}, n={int(totals.loc[high])})"
    )

def working_reviewed(state):
    raw = state.get("raw_df")
    working = state.get("cleaned_df")
    if raw is None or working is None or not is_survey_dataset(raw) or not is_survey_dataset(working):
        return False
    history = state.get("history", [])
    applied = -1
    reset = -1
    for i, operation in enumerate(history):
        if operation.get("Operation") == "Apply reviewed survey cleanup":
            applied = i
        if operation.get("Operation") == "Restore original dataset":
            reset = i
    return applied > reset and not normalize_id(working["ResponseId"]).dropna().duplicated().any()

def build_answers(raw, working=None):
    if not is_survey_dataset(raw):
        return []
    answers = []
    def add(i, answer, tables=None, note=None):
        answers.append({
            "id": f"Q{i}", "question": QUESTIONS[i-1],
            "answer": answer,
            "source": "Raw uploaded survey" if i <= 5 else "Reviewed working survey",
            "note": note or "",
            "tables": tables or []
        })

    add(1, f"{len(raw):,} uploaded records and {raw.shape[1]} columns. Unique responses are evaluated in Q3.")
    missing = pd.DataFrame({
        "Column": raw.columns, "Missing": raw.isna().sum().values,
        "Missing %": (raw.isna().mean().values*100).round(2)
    }).sort_values("Missing", ascending=False)
    worst = missing.iloc[0]
    add(2, f"{int((missing['Missing']>0).sum())} columns have missing cells; "
        f"{int(raw.isna().sum().sum()):,} missing cells in total. "
        f"Highest: {worst['Column']} ({worst['Missing %']:.2f}%).",
        [("Missing by column", missing)],
        "Blank/missing cells only; text markers are audited separately.")
    dup = duplicate_audit(raw)
    d = dict(zip(dup["Check"], dup["Count"]))
    add(3, f"{d['Exact extra duplicate rows']} exact extras, "
        f"{d['Repeated raw IDs (extra rows)']} repeated ID extras and "
        f"{d['IDs with _DUP suffix']} suffix-marked records. Normalized base IDs identify "
        f"{d['Extra records after normalizing base ID']} extra records; "
        f"{d['Base-ID extra records with differing payload']} have differing payloads.",
        [("Duplicate checks", dup)],
        "Ignoring the ID creates possible matches, not proof of duplicated people.")
    formatting = formatting_audit(raw)
    documented = formatting[formatting["Column"].isin([
        "Country","Education","Employment","Role","Industry","OrgSize",
        "JobSat","AIDaily","AISentiment","AITrust"
    ])]
    add(4, f"{len(formatting)} columns show whitespace or normalized spelling variants in raw text. "
        f"Documented targets observed: {', '.join(documented['Column'].astype(str))}.",
        [("Formatting evidence", formatting)],
        "Detection is case/whitespace based; counts overlap and numeric-text patterns may also appear.")
    anomalies = anomaly_audit(raw)
    suspect = anomalies[~anomalies["Observation"].str.contains("convertible", case=False, na=False)]
    examples = suspect.groupby("Column", sort=False).head(1)
    evidence = "; ".join(
        f"{row['Column']}: {row['Raw value']} ({row['Observation']})"
        for _, row in examples.iterrows()
    )
    add(5, f"{int(anomalies['Count'].sum())} value observations need review across the four target fields. "
        f"Examples: {evidence or 'none detected'}. "
        "Numeric text is convertible rather than necessarily invalid.",
        [("Raw anomalous/convertible values", anomalies)],
        "The 80-year duration ceiling is a documented analysis choice, not an official survey rule.")
    if working is None or not is_survey_dataset(working):
        return answers

    def freq_answer(i, columns, multi=False, extra_note=""):
        text, tables = distribution(working, columns, multi)
        note = ("Percentages use people answering each field. Multiple selections can exceed 100%." if multi
                else "Percentages use non-missing answers to each field.")
        add(i, text, tables, (note + " " + extra_note).strip())

    freq_answer(6, ["Age","Country"])
    freq_answer(7, ["Education","Employment"])
    freq_answer(8, ["Role","Industry"])

    work = num(working["WorkExp"])
    code = num(working["YearsCode"])
    experience = pd.DataFrame([
        {"Measurement": "Professional experience", "Valid N": work.count(),
         "Mean years": work.mean(), "Median years": work.median(),
         "Std years": work.std()},
        {"Measurement": "Coding experience", "Valid N": code.count(),
         "Mean years": code.mean(), "Median years": code.median(),
         "Std years": code.std()}
    ]).round(2)
    pairing = pd.DataFrame({"Work": work,"Code": code}).dropna()
    add(9, f"Professional experience: median {fmt(work.median())} years (n={work.count():,}); "
        f"coding experience: median {fmt(code.median())} years (n={code.count():,}). "
        f"Among {len(pairing):,} paired records, median coding minus professional experience "
        f"is {fmt((pairing['Code']-pairing['Work']).median())} years.",
        [("Experience summary", experience),
         ("Professional experience bands", frequency(years_band(work))[0]),
         ("Coding experience bands", frequency(years_band(code))[0])],
        "The two fields measure different concepts; paired and unpaired samples are identified.")
    freq_answer(10, ["OrgSize"])
    satisfaction = num(working["JobSat"])
    sat_table, sat_n = frequency(satisfaction)
    add(11, f"Job satisfaction median {fmt(satisfaction.median())}, mean {fmt(satisfaction.mean())}. "
        f"Most common score: {leading(sat_table,sat_n)}.",
        [("Distribution of scores",sat_table)],
        "Uses the observed 0-10 score; missing answers excluded.")

    salary = num(working["ConvertedCompYearly"])
    salary_n = int(salary.count())
    salary_metrics = pd.DataFrame([{
        "Valid N": salary_n, "Missing N": len(working)-salary_n,
        "Mean": salary.mean(), "Median": salary.median(),
        "Minimum": salary.min(), "Maximum": salary.max(),
        "Std": salary.std()
    }]).round(2)
    add(12, f"Mean {fmt(salary.mean())}; median {fmt(salary.median())}; "
        f"based on {salary_n:,}/{len(working):,} records.",
        [("Converted annual compensation statistics",salary_metrics)],
        "Common annualized scale; currency is not specified in the supplied dictionary. Remaining large values can affect the mean.")
    comp_groups = [
        ("Country",group_summary(working["Country"],salary)),
        ("Role",group_summary(working["Role"],salary)),
        ("Work experience band",group_summary(years_band(work),salary))
    ]
    add(13, ". ".join(range_summary(table,name) for name,table in comp_groups)+".",
        comp_groups, "Descriptive medians; only groups with >=20 valid paired values used for the written comparison. Tables include all available groups.")

    freq_answer(14, ["LanguagesHaveWorkedWith","LanguagesWantToWorkWith"], True)
    freq_answer(15, ["DatabasesHaveWorkedWith","CloudPlatHaveWorkedWith",
                     "WebFrameworkHaveWorkedWith","DevIDEHaveWorkedWith"], True)
    freq_answer(16, ["AISelect"], True)
    freq_answer(17, ["AIDaily"])
    freq_answer(18, ["AISentiment","AITrust"])
    freq_answer(19, ["AIWorkCurrentlyUse"], True)

    paired = pd.DataFrame({"JobSat": satisfaction,"WorkExp":work}).dropna()
    rho = (paired["JobSat"].corr(paired["WorkExp"],method="spearman")
           if len(paired)>=2 and paired.nunique().min()>1 else np.nan)
    relationships = [
        ("Employment vs job satisfaction",group_summary(working["Employment"],satisfaction)),
        ("Country vs job satisfaction",group_summary(working["Country"],satisfaction))
    ]
    strength = "unavailable"
    if pd.notna(rho):
        magnitude = "weak" if abs(rho) < 0.3 else "moderate" if abs(rho) < 0.7 else "strong"
        strength = "zero" if rho == 0 else f"{magnitude} {'positive' if rho > 0 else 'negative'}"
    add(20, f"Spearman correlation of job satisfaction and work experience: {fmt(rho,3)} "
        f"({strength}; paired n={len(paired):,}). " + ". ".join(range_summary(table,name) for name,table in relationships)+".",
        [("Paired correlation",pd.DataFrame([{"Spearman":rho,"Paired N":len(paired)}]))]+relationships,
        "Rank correlation and group summaries are descriptive, not tests of causation or statistical significance.")

    ai_groups = [
        (f"{response} by {group}",response_groups(working[group],working[response]))
        for group in ["Employment","Role"]
        for response in ["AITrust","AISentiment"]
    ]
    summaries = [f"{name}: {response_contrast(table)}" for name,table in ai_groups]
    add(21, ". ".join(summaries)+".",
        ai_groups, "Within-group percentages; up to six largest groups with at least 20 paired responses per comparison. Written summaries compare the most common response across those groups. No causal claim.")

    language, language_n = frequency(working["LanguagesHaveWorkedWith"], True)
    sentiment, sentiment_n = frequency(working["AISentiment"])
    insights = [
        f"1. Most used programming language: {leading(language,language_n)}.",
        f"2. Converted annual compensation median is {fmt(salary.median())}, "
        f"mean {fmt(salary.mean())}, from {salary_n:,}/{len(working):,} records.",
        f"3. Most common AI sentiment: {leading(sentiment,sentiment_n)}."
    ]
    add(22, " ".join(insights), note="These are descriptive findings from the reviewed working survey, not estimates of all developers worldwide.")
    return answers

def survey_report_tables(raw, working, reviewed):
    answers = build_answers(raw, working if reviewed else None)
    if not answers:
        return []
    summary = pd.DataFrame([
        {"ID":a["id"],"Question":a["question"],"Answer":a["answer"],
         "Source / Method":a["source"] + (". "+a["note"] if a["note"] else "")}
        for a in answers
    ])
    output = [("Survey Questions and Answers",summary)]
    # Preserve the full missing/format/anomaly audit and selected comparative evidence.
    for a in answers:
        if a["id"] in {"Q2","Q3","Q4","Q5","Q9","Q12","Q13","Q20","Q21"}:
            for title, table in a["tables"]:
                if a["id"] in {"Q13","Q20"} and "N" in table.columns:
                    title += " (groups with at least 20 paired values)"
                    table = table[table["N"] >= 20]
                output.append((f"{a['id']} - {title}",table))
    return output

def show_survey_answers():
    import streamlit as st
    from modules.data_loader import display_safe

    raw = st.session_state.raw_df
    reviewed = working_reviewed(st.session_state)
    working = st.session_state.cleaned_df if reviewed else None

    st.subheader("Stack Overflow Survey Questions")
    st.caption("These answers use the complete survey, not the general EDA filters above.")
    if not reviewed:
        st.warning(
            "Q1-Q5 are available from the raw upload. Apply the reviewed "
            "survey cleanup in Data Cleaning to unlock Q6-Q22."
        )
    answers = st.cache_data(show_spinner=False)(build_answers)(raw, working)
    st.metric("Questions available", f"{len(answers)} / 22")
    if not answers:
        return

    position = st.selectbox(
        "Select analysis question",
        list(range(len(answers))),
        format_func=lambda i: f"{answers[i]['id']} — {answers[i]['question']}",
        key="survey_question_selection"
    )
    answer = answers[position]
    st.subheader(answer["question"])
    st.caption(answer["source"])
    st.write(answer["answer"])
    if answer["note"]:
        st.caption(answer["note"])
    for title, table in answer["tables"]:
        st.markdown(f"**{title}**")
        st.dataframe(display_safe(table), hide_index=True, width="stretch")
    csv = pd.DataFrame([
        {"Question": a["id"] + " - " + a["question"], "Answer": a["answer"],
         "Source": a["source"], "Method": a["note"]}
        for a in answers
    ]).to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "Download available answers (CSV)",
        data=csv,
        file_name="survey_answers.csv",
        mime="text/csv"
    )
