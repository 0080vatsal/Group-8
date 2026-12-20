import os
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ---------------------------------------------------------
# Page Config
# ---------------------------------------------------------
st.set_page_config(
    page_title="Indian Bank Analytics Dashboard",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------
# Data Loading Helpers
# ---------------------------------------------------------
def resolve_path(filename, folder):
    """Find file whether app.py is run from repo root or a subfolder."""
    candidates = [
        os.path.join(folder, filename),
        filename,
        os.path.join("BankAnalytics-Grp8", folder, filename),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None

@st.cache_data
def load_raw_data():
    path = resolve_path("Grp8_Madhav.xlsx", "data")
    if path is None:
        return None
    raw = pd.read_excel(path, sheet_name=0, header=None)
    header_idx = raw[
        raw.apply(lambda r: r.astype(str).str.contains("Bank", case=False).any(), axis=1)
    ].index[0]
    df = pd.read_excel(path, sheet_name=0, header=header_idx)
    df = df.dropna(axis=1, how="all").dropna(how="all").copy()
    df.columns = [str(c).strip() for c in df.columns]
    df["Bank"] = df["Bank"].astype(str).str.strip()
    df["FY_Start"] = df["Fiscal Year"].astype(str).str.extract(r"(\d{4})").astype(int)
    df = df.sort_values(["Bank", "FY_Start"]).reset_index(drop=True)

    id_cols = ["Bank", "Fiscal Year", "FY_Start"]
    num_cols = [c for c in df.columns if c not in id_cols]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
        df[c] = df.groupby("Bank")[c].transform(lambda s: s.fillna(s.median()))
        df[c] = df[c].fillna(df[c].median())
    return df

@st.cache_data
def load_csv(filename):
    path = resolve_path(filename, "outputs")
    if path is None:
        # Handle fallback browser-download names if run locally without renaming
        alt = filename.replace(".csv", " (1).csv")
        path = resolve_path(alt, "outputs")
    if path is None:
        return None
    return pd.read_csv(path)

df = load_raw_data()
bank_scores = load_csv("bank_scores.csv")
chaid_nodes = load_csv("course_chaid_nodes.csv")
logodds = load_csv("course_logodds.csv")
garch = load_csv("garch_summary.csv")
ml_metrics = load_csv("ml_metrics.csv")
rebalancing = load_csv("rebalancing.csv")
strategy_comp = load_csv("strategy_comparison.csv")

# ---------------------------------------------------------
# Sidebar Navigation & Filters
# ---------------------------------------------------------
st.sidebar.title("🏦 Bank Analytics")
st.sidebar.caption("6 Indian Banks • FY2016-17 to FY2025-26")

page = st.sidebar.radio(
    "Navigate",
    [
        "Overview & Scorecard",
        "Fundamental Trends",
        "ML & Statistical Models",
        "Portfolio & Algo Trading",
        "Raw Data Explorer",
    ],
)

if df is not None:
    all_banks = sorted(df["Bank"].unique().tolist())
    selected_banks = st.sidebar.multiselect(
        "Filter Banks", all_banks, default=all_banks
    )
    if not selected_banks:
        selected_banks = all_banks
    fy_min, fy_max = int(df["FY_Start"].min()), int(df["FY_Start"].max())
    fy_range = st.sidebar.slider("Fiscal Year Start Range", fy_min, fy_max, (fy_min, fy_max))
    df_filt = df[
        (df["Bank"].isin(selected_banks))
        & (df["FY_Start"] >= fy_range[0])
        & (df["FY_Start"] <= fy_range[1])
    ].copy()
else:
    selected_banks = []
    df_filt = None

st.sidebar.markdown("---")
st.sidebar.info("Source: `BankAnalytics_Grp8_Madhav_v2.ipynb` & `Grp8_Madhav.xlsx`")

# ---------------------------------------------------------
# Page 1: Overview & Scorecard
# ---------------------------------------------------------
if page == "Overview & Scorecard":
    st.title("Indian Bank Analytics Dashboard")
    st.markdown(
        "End-to-end empirical analysis of **6 Indian private & public sector banks** "
        "across a balanced 10-year panel (**FY2016-17 to FY2025-26**)."
    )

    if df_filt is not None and not df_filt.empty:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Banks Selected", f"{df_filt['Bank'].nunique()}")
        c2.metric("Observations", f"{len(df_filt)}")
        c3.metric("Avg ROA (%)", f"{df_filt['ROA (%)'].mean() * 100:.2f}%")
        c4.metric("Avg GNPA (%)", f"{df_filt['GNPA (%)'].mean() * 100:.2f}%")

    if bank_scores is not None:
        st.subheader("Composite Fundamental Ranking (Z-Score)")
        bs_filt = bank_scores[bank_scores["Bank"].isin(selected_banks)].sort_values(
            "Composite_Score", ascending=True
        )
        fig = px.bar(
            bs_filt,
            x="Composite_Score",
            y="Bank",
            orientation="h",
            color="Composite_Score",
            color_continuous_scale="RdYlGn",
            text=bs_filt["Composite_Score"].round(3),
            title="Composite Fundamental Score by Bank",
        )
        fig.update_layout(height=380, coloraxis_showscale=False, yaxis_title="")
        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(
            bank_scores.sort_values("Composite_Score", ascending=False).style.format(
                {c: "{:+.3f}" for c in bank_scores.columns if c != "Bank"}
            ),
            use_container_width=True,
        )

    st.subheader("Key Project Highlights")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(
            """
            - **Top Fundamental Performers:** DCB Bank (`+0.951`), Federal Bank (`+0.662`), and Karnataka Bank (`+0.536`).
            - **Best ML Model:** Gradient Boosting (**ROC AUC: 0.918**, **F1: 0.875**, **Recall: 1.000**).
            - **Key Logistic Predictor:** `P/B (x)_lag1` (`p = 0.015`, Odds Ratio = `0.168`).
            """
        )
    with col_b:
        st.markdown(
            """
            - **Portfolio Rebalancing:** Annual rebalancing (`+180.39%` total return, `10.86%` CAGR) beat Buy & Hold (`+138.05%`, `9.06%` CAGR).
            - **Top Trading Strategy:** `SMA_Trend` (mean return `+187.60%`, mean Sharpe `0.62`, profitable on all 6 banks).
            - **Multicollinearity:** All core VIF values are below `5.0`.
            """
        )

# ---------------------------------------------------------
# Page 2: Fundamental Trends
# ---------------------------------------------------------
elif page == "Fundamental Trends":
    st.title("Fundamental Bank Trends (FY2016-17 to FY2025-26)")

    if df_filt is None or df_filt.empty:
        st.error("Could not load `data/Grp8_Madhav.xlsx`. Make sure it exists in the `data/` folder.")
    else:
        metric_options = [
            "ROA (%)", "ROE (%)", "NIM (%)", "GNPA (%)", "NNPA (%)",
            "CRAR (%)", "Cost-to-Income (%)", "Loan-to-Deposit (%)",
            "LCR (%)", "P/B (x)", "Annual Stock Return (%)", "Stock Volatility (%)"
        ]
        avail_metrics = [m for m in metric_options if m in df_filt.columns]
        selected_metric = st.selectbox("Select Metric to Visualize", avail_metrics, index=0)

        plot_df = df_filt.copy()
        pct_scale = "(%)" in selected_metric
        if pct_scale:
            plot_df[selected_metric] = plot_df[selected_metric] * 100.0

        fig = px.line(
            plot_df,
            x="FY_Start",
            y=selected_metric,
            color="Bank",
            markers=True,
            title=f"{selected_metric} Trend by Bank",
            labels={"FY_Start": "Fiscal Year Start"},
        )
        fig.update_layout(height=440, hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Side-by-Side Core Ratios (ROA, ROE, GNPA)")
        core_df = df_filt.copy()
        for col in ["ROA (%)", "ROE (%)", "GNPA (%)"]:
            if col in core_df.columns:
                core_df[col] = core_df[col] * 100.0
        c1, c2, c3 = st.columns(3)
        for container, col in zip([c1, c2, c3], ["ROA (%)", "ROE (%)", "GNPA (%)"]):
            if col in core_df.columns:
                f_sub = px.line(core_df, x="FY_Start", y=col, color="Bank", markers=True, title=col)
                f_sub.update_layout(height=300, showlegend=False, xaxis_title="")
                container.plotly_chart(f_sub, use_container_width=True)

# ---------------------------------------------------------
# Page 3: ML & Statistical Models
# ---------------------------------------------------------
elif page == "ML & Statistical Models":
    st.title("Machine Learning & Statistical Modeling")

    if ml_metrics is not None:
        st.subheader("ML Model Comparison (Lag-1 Return Direction)")
        melted = ml_metrics.melt(id_vars="Model", var_name="Metric", value_name="Score")
        fig_ml = px.bar(
            melted,
            x="Metric",
            y="Score",
            color="Model",
            barmode="group",
            text=melted["Score"].round(2),
            title="Classification Performance Across Models",
        )
        fig_ml.update_layout(height=400, yaxis_range=[0, 1.12])
        st.plotly_chart(fig_ml, use_container_width=True)
        st.dataframe(ml_metrics.style.format({c: "{:.3f}" for c in ml_metrics.columns if c != "Model"}), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        if chaid_nodes is not None:
            st.subheader("CHAID Decision Tree Nodes")
            cn = chaid_nodes.copy()
            cn["Label"] = cn.apply(lambda r: f"Node {int(r['Node_ID'])} (d={int(r['Depth'])}, n={int(r['N'])})", axis=1)
            cn["Pos_Rate_Pct"] = cn["Pos_Rate"] * 100.0
            fig_chaid = px.bar(
                cn,
                x="Label",
                y="Pos_Rate_Pct",
                color="Pos_Rate_Pct",
                color_continuous_scale="RdBu",
                text=cn["Pos_Rate_Pct"].apply(lambda x: f"{x:.1f}%"),
                title="Positive Return Rate (%) by Node",
            )
            fig_chaid.add_hline(y=50, line_dash="dash", line_color="gray", annotation_text="Baseline (50%)")
            fig_chaid.update_layout(height=360, coloraxis_showscale=False, yaxis_title="Positive Rate (%)", xaxis_title="")
            st.plotly_chart(fig_chaid, use_container_width=True)

    with col2:
        if garch is not None:
            st.subheader("GARCH(1,1) Volatility Model")
            st.dataframe(garch.style.format({"Value": "{:.4f}", "P_Value": "{:.4f}"}), use_container_width=True)
            gp = garch[garch["Parameter"].isin(["alpha[1]", "beta[1]"])]
            if not gp.empty:
                fig_g = px.bar(
                    gp,
                    x="Parameter",
                    y="Value",
                    text=gp["Value"].round(4),
                    title="GARCH(1,1) Persistence Parameters",
                )
                fig_g.update_layout(height=280, yaxis_range=[0, 1.0])
                st.plotly_chart(fig_g, use_container_width=True)

    if logodds is not None:
        st.subheader("Logistic Regression — Log-Odds Coefficients (95% CI)")
        lo = logodds[logodds["Feature"] != "const"].copy().sort_values("Log_Odds_Coef")
        lo["CI_95"] = 1.96 * lo["Std_Err"]
        lo["Color"] = np.where(lo["Log_Odds_Coef"] >= 0, "Positive", "Negative")
        fig_lo = go.Figure()
        for grp, clr in [("Positive", "#2ca02c"), ("Negative", "#d62728")]:
            sub = lo[lo["Color"] == grp]
            fig_lo.add_trace(
                go.Scatter(
                    x=sub["Log_Odds_Coef"],
                    y=sub["Feature"],
                    mode="markers",
                    name=grp,
                    marker=dict(color=clr, size=10),
                    error_x=dict(type="data", array=sub["CI_95"], color="gray", thickness=1.5),
                )
            )
        fig_lo.add_vline(x=0, line_dash="dash", line_color="red")
        fig_lo.update_layout(height=460, xaxis_title="Log-Odds Coefficient (± 1.96 SE)", yaxis_title="")
        st.plotly_chart(fig_lo, use_container_width=True)
        st.dataframe(logodds.style.format({
            "Log_Odds_Coef": "{:+.3f}", "Std_Err": "{:.3f}",
            "Z_Stat": "{:+.3f}", "P_Value": "{:.3f}", "Odds_Ratio": "{:.3f}"
        }), use_container_width=True)

# ---------------------------------------------------------
# Page 4: Portfolio & Algo Trading
# ---------------------------------------------------------
elif page == "Portfolio & Algo Trading":
    st.title("Portfolio Rebalancing & Algorithmic Trading")

    if rebalancing is not None:
        st.subheader("Annual Rebalanced vs. Buy and Hold (Base = 100)")
        c1, c2 = st.columns(2)
        with c1:
            fig_r1 = px.bar(
                rebalancing,
                x="Strategy",
                y="Final_Value_100",
                color="Strategy",
                text=rebalancing["Final_Value_100"].round(2),
                title="Final Portfolio Value (Base = 100)",
            )
            fig_r1.update_layout(height=340, showlegend=False)
            st.plotly_chart(fig_r1, use_container_width=True)
        with c2:
            fig_r2 = px.bar(
                rebalancing,
                x="Strategy",
                y="CAGR_Pct",
                color="Strategy",
                text=rebalancing["CAGR_Pct"].apply(lambda x: f"{x:.2f}%"),
                title="Annualized Return — CAGR (%)",
            )
            fig_r2.update_layout(height=340, showlegend=False)
            st.plotly_chart(fig_r2, use_container_width=True)

    if strategy_comp is not None:
        st.subheader("Algorithmic Trading Strategy Comparison")
        sc_filt = strategy_comp[strategy_comp["Bank"].isin(selected_banks)].copy()

        piv_ret = sc_filt.pivot(index="Bank", columns="Strategy", values="Cum_Return_Pct")
        piv_shr = sc_filt.pivot(index="Bank", columns="Strategy", values="Sharpe")

        c1, c2 = st.columns(2)
        with c1:
            fig_h1 = px.imshow(
                piv_ret.round(1),
                text_auto=True,
                color_continuous_scale="RdYlGn",
                title="Cumulative Return (%) by Bank & Strategy",
                aspect="auto",
            )
            fig_h1.update_layout(height=380)
            st.plotly_chart(fig_h1, use_container_width=True)
        with c2:
            fig_h2 = px.imshow(
                piv_shr.round(2),
                text_auto=True,
                color_continuous_scale="RdYlGn",
                title="Sharpe Ratio by Bank & Strategy",
                aspect="auto",
            )
            fig_h2.update_layout(height=380)
            st.plotly_chart(fig_h2, use_container_width=True)

        summary = sc_filt.groupby("Strategy").agg(
            Mean_Return_Pct=("Cum_Return_Pct", "mean"),
            Median_Return_Pct=("Cum_Return_Pct", "median"),
            Min_Return_Pct=("Cum_Return_Pct", "min"),
            Max_Return_Pct=("Cum_Return_Pct", "max"),
            Mean_Sharpe=("Sharpe", "mean"),
            Max_Sharpe=("Sharpe", "max"),
        ).sort_values("Mean_Sharpe", ascending=False)
        st.dataframe(summary.style.format("{:.2f}"), use_container_width=True)

# ---------------------------------------------------------
# Page 5: Raw Data Explorer
# ---------------------------------------------------------
elif page == "Raw Data Explorer":
    st.title("Raw Data Explorer")
    if df_filt is not None:
        st.dataframe(df_filt, use_container_width=True)
        csv_bytes = df_filt.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Filtered Data as CSV",
            data=csv_bytes,
            file_name="filtered_bank_data.csv",
            mime="text/csv",
        )
    else:
        st.error("Raw dataset `Grp8_Madhav.xlsx` not found.")
