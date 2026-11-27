from __future__ import annotations

import os

import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from dotenv import load_dotenv

from portfolio.churn import (
    NUMERIC_FEATURES,
    TARGET,
    load_features,
    retention_recommendation,
    run_churn_analysis,
    shap_explanations,
)
from portfolio.database import DB_PATH, connect, initialize_database
from portfolio.text_to_sql import (
    BENCHMARK,
    execute_readonly,
    generate_local_sql,
    generate_sql,
    retrieve,
    run_retrieval_benchmark,
)

load_dotenv()


st.set_page_config(
    page_title="Signal | Business Intelligence Lab",
    page_icon="S",
    layout="wide",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #17243b;
        --muted: #64748b;
        --teal: #0c8b83;
        --teal-dark: #096e69;
        --line: #e5eaf0;
        --surface: #ffffff;
    }
    html, body, [class*="css"] { font-family: 'Segoe UI', sans-serif; }
    .stApp { background: #f5f7fa; color: var(--ink); }
    [data-testid="stHeader"] { background: rgba(245,247,250,.92); }
    [data-testid="stToolbar"], #MainMenu, footer { visibility: hidden; }
    [data-testid="stSidebar"] {
        background: #101d31;
        border-right: 1px solid #26364b;
    }
    [data-testid="stSidebar"] * { color: #e8eef5; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #a9b8cb; }
    [data-testid="stSidebar"] [role="radiogroup"] label {
        background: transparent;
        border-radius: 9px;
        padding: 8px 10px;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
        background: #20344c;
    }
    h1, h2, h3 { color: var(--ink); font-family: 'Segoe UI', sans-serif; letter-spacing: -.035em; }
    h1 { font-size: 2rem !important; }
    [data-testid="stMetric"] {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 12px;
        padding: 18px 20px;
        box-shadow: 0 2px 8px rgba(16, 29, 49, .035);
    }
    [data-testid="stMetricLabel"] p { color: var(--muted); font-size: .82rem; }
    [data-testid="stMetricValue"] { color: var(--ink); font-family: 'Segoe UI', sans-serif; }
    [data-testid="stButton"] > button {
        border-radius: 8px;
        min-height: 42px;
        font-weight: 600;
        border: 1px solid #d6dee8;
    }
    [data-testid="stButton"] > button[kind="primary"] {
        background: var(--teal);
        border-color: var(--teal);
    }
    [data-testid="stButton"] > button[kind="primary"]:hover {
        background: var(--teal-dark);
        border-color: var(--teal-dark);
    }
    [data-testid="stDataFrame"], [data-testid="stPlotlyChart"] {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 12px;
        overflow: hidden;
    }
    [data-testid="stExpander"] {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 10px;
    }
    .eyebrow {
        color: #71d5c9;
        font-size: .72rem;
        font-weight: 700;
        letter-spacing: .13em;
        text-transform: uppercase;
        margin-bottom: 12px;
    }
    .hero {
        background: linear-gradient(112deg, #14253c 0%, #1b3850 58%, #126d70 100%);
        border: 1px solid #274258;
        border-radius: 18px;
        padding: 36px 40px;
        color: #eef7fa;
        margin: 4px 0 24px;
        box-shadow: 0 12px 32px rgba(16, 29, 49, .12);
    }
    .hero h1 {
        color: #fff;
        font-size: clamp(2rem, 3.2vw, 2.8rem) !important;
        line-height: 1.15;
        max-width: 760px;
        margin: 0 0 12px;
    }
    .hero p { color: #c4d5e0; max-width: 680px; font-size: 1.02rem; line-height: 1.65; }
    .project-card {
        background: white;
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 22px 24px 18px;
        min-height: 168px;
        box-shadow: 0 3px 12px rgba(16, 29, 49, .035);
        margin: 4px 0 12px;
    }
    .project-card .tag {
        color: var(--teal-dark);
        font-size: .7rem;
        font-weight: 700;
        letter-spacing: .1em;
        text-transform: uppercase;
    }
    .project-card h3 { font-size: 1.15rem; margin: 9px 0 7px; }
    .project-card p { color: var(--muted); font-size: .9rem; line-height: 1.55; margin: 0; }
    .section-kicker {
        color: var(--teal-dark);
        font-size: .72rem;
        font-weight: 700;
        letter-spacing: .11em;
        text-transform: uppercase;
        margin-bottom: 5px;
    }
    .chart-heading {
        color: #17243b;
        font-family: 'Segoe UI', sans-serif;
        font-size: 1rem;
        font-weight: 650;
        line-height: 1.4;
        margin: 14px 0 2px;
    }
    .step {
        border-top: 1px solid var(--line);
        padding: 15px 3px;
    }
    .step strong { color: var(--ink); }
    .step span { color: var(--muted); font-size: .9rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def setup_database():
    return initialize_database()


@st.cache_data(show_spinner=False)
def dashboard_stats():
    features = load_features()
    connection = connect()
    try:
        orders = int(connection.execute("SELECT COUNT(*) FROM orders").fetchone()[0])
        states = pd.read_sql_query(
            """SELECT c.customer_state, ROUND(SUM(p.payment_value), 0) AS revenue
               FROM order_payments p
               JOIN orders o ON o.order_id = p.order_id
               JOIN customers c ON c.customer_id = o.customer_id
               GROUP BY c.customer_state ORDER BY revenue DESC LIMIT 6""",
            connection,
        )
    finally:
        connection.close()
    contract_churn = (
        features.groupby("contract_type", as_index=False)["churned"]
        .mean()
        .rename(columns={"churned": "Churn rate"})
    )
    return {
        "features": features,
        "orders": orders,
        "states": states,
        "contract_churn": contract_churn,
    }


def style_chart(figure):
    figure.update_layout(
        template="plotly_white",
        font={"family": "Segoe UI, sans-serif", "size": 12, "color": "#17243b"},
        title_font={"family": "Segoe UI, sans-serif", "size": 15, "color": "#17243b"},
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
    )
    figure.update_xaxes(
        title_font_color="#475569",
        tickfont_color="#475569",
        gridcolor="#e8edf2",
        zerolinecolor="#d5dde7",
    )
    figure.update_yaxes(
        title_font_color="#475569",
        tickfont_color="#475569",
        gridcolor="#e8edf2",
        zerolinecolor="#d5dde7",
    )
    return figure


def navigate_to(section):
    st.session_state["project_nav"] = section


setup_database()
st.sidebar.markdown(
    """
    <div style="padding: 8px 2px 22px">
      <div style="font:800 1.35rem 'Segoe UI',sans-serif;color:#fff;letter-spacing:-.04em">
        <span style="color:#52c9b8">S</span>ignal
      </div>
      <div style="font-size:.77rem;color:#91a5ba;margin-top:3px">BUSINESS INTELLIGENCE LAB</div>
    </div>
    """,
    unsafe_allow_html=True,
)
page = st.sidebar.radio(
    "WORKSPACE",
    ["Overview", "Churn studio", "SQL copilot"],
    key="project_nav",
)
st.sidebar.markdown("---")
st.sidebar.caption("DATA SOURCE")
st.sidebar.markdown("Synthetic telecom + commerce")
st.sidebar.caption("LOCAL SQLITE  ·  READ-ONLY SQL")
st.sidebar.markdown("---")
api_base_url = (
    os.getenv("OPENROUTER_BASE_URL")
    or os.getenv("OPENAI_BASE_URL")
    or "https://openrouter.ai/api/v1"
)
llm_model = st.sidebar.text_input(
    "OpenRouter model",
    value=os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini"),
    key="llm_model",
    help="Use an OpenRouter model ID, for example openai/gpt-4o-mini.",
)
api_key = st.sidebar.text_input(
    "OpenRouter API key",
    value=os.getenv("OPENROUTER_API_KEY", os.getenv("OPENAI_API_KEY", "")),
    type="password",
    key="llm_api_key",
    help="Kept in this app session only. Sent to OpenRouter only when you request an LLM action.",
).strip()
st.sidebar.caption(
    "OpenRouter connected" if api_key else "OpenRouter key optional · local features work without it"
)

if page == "Overview":
    stats = dashboard_stats()
    features = stats["features"]
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">DATA SCIENCE · DECISION INTELLIGENCE</div>
          <h1>From business questions to better decisions.</h1>
          <p>Explore customer-retention signals, quantify campaign trade-offs, and
          query a realistic commerce database in plain language — all in one workspace.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Telecom customers", f"{len(features):,}")
    col2.metric("Observed churn", f"{features[TARGET].mean():.1%}")
    col3.metric("Commerce orders", f"{stats['orders']:,}")
    col4.metric("Relational tables", "9", "2 business domains")

    st.markdown("<div class='section-kicker'>CHOOSE A WORKSPACE</div>", unsafe_allow_html=True)
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown(
            """
            <div class="project-card">
              <div class="tag">01 · RETENTION ANALYTICS</div>
              <h3>Customer churn studio</h3>
              <p>Compare predictive models, tune offers to business costs, and explain
              individual risk with SHAP.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button(
            "Explore churn analysis  →",
            type="primary",
            width="stretch",
            on_click=navigate_to,
            args=("Churn studio",),
        )
    with right:
        st.markdown(
            """
            <div class="project-card">
              <div class="tag">02 · NATURAL LANGUAGE DATA</div>
              <h3>Text-to-SQL copilot</h3>
              <p>Turn business questions into validated, read-only SQL and measure
              retrieval quality across 45 examples.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.button(
            "Explore SQL assistant  →",
            width="stretch",
            on_click=navigate_to,
            args=("SQL copilot",),
        )

    st.markdown("<div class='section-kicker'>A QUICK LOOK AT THE DATA</div>", unsafe_allow_html=True)
    chart_left, chart_right = st.columns(2, gap="large")
    with chart_left:
        st.markdown(
            "<div class='chart-heading'>Churn is highest on flexible contracts</div>",
            unsafe_allow_html=True,
        )
        st.plotly_chart(
            style_chart(
                px.bar(
                    stats["contract_churn"],
                    x="contract_type",
                    y="Churn rate",
                    color="contract_type",
                    color_discrete_sequence=["#74b7af", "#148b83", "#1a5268"],
                    labels={"contract_type": "Contract", "Churn rate": "Share of customers"},
                ).update_layout(
                    showlegend=False,
                    margin=dict(l=12, r=12, t=12, b=12),
                    yaxis_tickformat=".0%",
                )
            ),
            width="stretch",
            theme=None,
        )
    with chart_right:
        st.markdown(
            "<div class='chart-heading'>Commerce revenue by customer state</div>",
            unsafe_allow_html=True,
        )
        st.plotly_chart(
            style_chart(
                px.bar(
                    stats["states"],
                    x="customer_state",
                    y="revenue",
                    labels={"customer_state": "State", "revenue": "Payment revenue ($)"},
                    color_discrete_sequence=["#148b83"],
                ).update_layout(
                    margin=dict(l=12, r=12, t=12, b=12),
                )
            ),
            width="stretch",
            theme=None,
        )
    with st.expander("How this portfolio works"):
        st.markdown(
            """
            <div class="step"><strong>01 &nbsp; Build features</strong><br>
            <span>SQL joins, window functions, and grouped rollups combine telecom tables.</span></div>
            <div class="step"><strong>02 &nbsp; Model and measure</strong><br>
            <span>Cross-validation, probability calibration, and cost-based decisions estimate campaign value.</span></div>
            <div class="step"><strong>03 &nbsp; Ask the data</strong><br>
            <span>Schema retrieval grounds SQL generation; the validator permits read-only queries only.</span></div>
            <div class="step"><strong>04 &nbsp; Evaluate honestly</strong><br>
            <span>45 paraphrased questions benchmark retrieval; demo records and savings are synthetic estimates.</span></div>
            """,
            unsafe_allow_html=True,
        )
    st.caption("Synthetic demonstration data · SQLite database: %s" % DB_PATH)

elif page == "Churn studio":
    st.markdown("<div class='section-kicker'>RETENTION ANALYTICS · 01</div>", unsafe_allow_html=True)
    st.title("Customer churn studio")
    st.write(
        "Find customers at risk, compare model quality, and decide when a retention offer is worth its cost."
    )
    with st.expander("Business assumptions", expanded=True):
        col_a, col_b, col_c = st.columns(3)
        lost_value = col_a.number_input("Value of a lost customer ($)", 100, 10000, 900, 50)
        offer_cost = col_b.number_input("Cost per retention offer ($)", 5, 1000, 60, 5)
        save_rate = col_c.slider("Offer success rate (%)", 5, 80, 30) / 100
        st.caption(
            "Expected campaign cost counts the full cost of every offer and the "
            "unsaved share of contacted churners. Threshold selection uses nested "
            "out-of-fold calibrated probabilities."
        )
    if st.button("Run model comparison", type="primary"):
        with st.spinner("Comparing models and calibrating probabilities..."):
            st.session_state["churn_analysis"] = run_churn_analysis(
                load_features(), lost_value, offer_cost, save_rate
            )
    analysis = st.session_state.get("churn_analysis")
    if analysis:
        st.subheader("Model comparison (3-fold stratified cross-validation)")
        st.dataframe(analysis["model_scores"], width="stretch", hide_index=True)
        st.success(
            "Selected %s · out-of-fold ROC-AUC %.3f · PR-AUC %.3f"
            % (analysis["winner"], analysis["oof_roc_auc"], analysis["oof_pr_auc"])
        )
        col1, col2, col3 = st.columns(3)
        col1.metric("Cost-optimized threshold", "%.2f" % analysis["threshold"])
        col2.metric("Estimated campaign savings", "$%s" % format(analysis["expected_savings"], ",.0f"))
        col3.metric("Customers in SQL feature set", "%s" % len(analysis["features"]))
        st.caption(
            "Savings are a synthetic-data estimate against no intervention, not a "
            "causal experiment. Validate offer lift and customer value before deployment."
        )
        threshold_chart = style_chart(
            px.line(
                analysis["thresholds"],
                x="Threshold",
                y="Expected cost",
                title="Expected retention cost by decision threshold",
            )
        )
        threshold_chart.add_vline(x=analysis["threshold"], line_dash="dash")
        st.plotly_chart(threshold_chart, width="stretch", theme=None)
        st.subheader("Calibration")
        st.plotly_chart(
            style_chart(
                px.line(
                    analysis["calibration"],
                    x="Predicted risk",
                    y="Observed churn",
                    markers=True,
                    title="Calibration curve (final fit; out-of-fold scores drive threshold)",
                ).add_shape(
                    type="line",
                    x0=0,
                    y0=0,
                    x1=1,
                    y1=1,
                    line={"dash": "dash"},
                )
            ),
            width="stretch",
            theme=None,
        )
        features = analysis["features"]
        customer_options = features["customer_id"].tolist()
        chosen = st.selectbox("Explain a customer", customer_options)
        index = int(features.index[features["customer_id"] == chosen][0])
        risk = float(analysis["model"].predict_proba(
            features[NUMERIC_FEATURES + ["contract_type", "internet_service"]].iloc[[index]]
        )[0, 1])
        st.metric("Calibrated churn risk", "%.1f%%" % (risk * 100))
        if st.button("Explain selected customer with SHAP"):
            with st.spinner("Calculating SHAP contributions..."):
                names, values = shap_explanations(analysis, [index])
                contributions = values[0]
                top_order = contributions.argsort()[::-1][:8]
                explanation = pd.DataFrame(
                    {
                        "Feature": [names[i].replace("numeric__", "").replace("categorical__", "") for i in top_order],
                        "SHAP value (risk direction)": contributions[top_order],
                    }
                )
                st.plotly_chart(
                    style_chart(
                        px.bar(
                            explanation.sort_values("SHAP value (risk direction)"),
                            x="SHAP value (risk direction)",
                            y="Feature",
                            orientation="h",
                            title="Largest local SHAP contributions",
                        )
                    ),
                    width="stretch",
                    theme=None,
                )
                drivers = [
                    (names[i], float(contributions[i]))
                    for i in contributions.argsort()[::-1]
                    if contributions[i] > 0
                ][:3]
                st.subheader("Plain-language retention action")
                try:
                    recommendation = retention_recommendation(
                        int(chosen),
                        drivers,
                        api_key=api_key or None,
                        api_base_url=api_base_url,
                        model=llm_model,
                    )
                    st.write(recommendation)
                except (requests.RequestException, ValueError) as error:
                    st.error("LLM recommendation failed: %s" % error)
                if not api_key:
                    st.caption("Using local SHAP-grounded recommendation. Add an OpenRouter key in the sidebar for LLM wording.")
    else:
        preview = load_features()
        st.metric("Customers ready for analysis", len(preview))
        st.dataframe(preview.head(8), width="stretch", hide_index=True)

elif page == "SQL copilot":
    st.markdown("<div class='section-kicker'>NATURAL LANGUAGE DATA · 02</div>", unsafe_allow_html=True)
    st.title("Text-to-SQL copilot")
    st.write(
        "Ask a question about the shared business database. Schema and example retrieval "
        "grounds each query. SQL is validated against the database schema and executed read-only."
    )
    if not api_key:
        st.warning(
            "OpenRouter is not connected. Local RAG mode still matches your question to a "
            "vetted example and runs it without an API key."
        )
    sql_mode = st.radio(
        "Query mode",
        ["Local RAG · no API key", "OpenRouter · LLM"],
        index=1 if api_key else 0,
        horizontal=True,
        key="sql_generation_mode",
    )
    question = st.text_input(
        "Business question",
        placeholder="Which states generate the most payment revenue?",
    )
    if question:
        with st.expander("Retrieved schema examples"):
            for example in retrieve(question):
                st.markdown("**%s**" % example.question)
                st.code(example.sql, language="sql")
        button_label = (
            "Generate with OpenRouter"
            if sql_mode == "OpenRouter · LLM"
            else "Find matching query and run"
        )
        if st.button(button_label, type="primary"):
            try:
                if sql_mode == "OpenRouter · LLM":
                    if not api_key:
                        raise ValueError(
                            "Enter an OpenRouter API key in the sidebar, or choose Local RAG mode."
                        )
                    generated = generate_sql(
                        question,
                        api_key=api_key,
                        api_base_url=api_base_url,
                        model=llm_model,
                    )
                else:
                    generated = generate_local_sql(question)
                st.code(generated["sql"], language="sql")
                if sql_mode == "Local RAG · no API key":
                    st.caption(
                        "Local RAG matched “%s” (similarity %.2f). This is a vetted example query, not LLM-generated SQL."
                        % (generated["matched_question"], generated["similarity"])
                    )
                result = execute_readonly(generated["sql"])
                st.dataframe(result, width="stretch", hide_index=True)
                st.caption("Returned %d row(s), capped at 200." % len(result))
            except (ValueError, OSError, requests.RequestException) as error:
                st.error(str(error))
    st.divider()
    st.subheader("45-question retrieval benchmark")
    st.write(
        "Leave-one-question-out evaluation: each test question is removed from retrieval, "
        "its nearest paraphrase supplies SQL, and its result is compared with the gold query. "
        "This measures the local retrieval baseline, not hosted-LLM accuracy."
    )
    if st.button("Run benchmark"):
        with st.spinner("Evaluating 45 question/SQL pairs..."):
            st.session_state["benchmark"] = run_retrieval_benchmark()
    benchmark = st.session_state.get("benchmark")
    if benchmark:
        st.metric(
            "Result-set accuracy",
            "%.1f%%" % (benchmark["accuracy"] * 100),
            "%d question/SQL pairs" % benchmark["n_questions"],
        )
        st.dataframe(benchmark["category_scores"], width="stretch", hide_index=True)
        with st.expander("See all benchmark questions and outcomes"):
            st.dataframe(benchmark["results"], width="stretch", hide_index=True)
    else:
        st.caption("%d question/SQL pairs included." % len(BENCHMARK))
