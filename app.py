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
    page_title="Indian Bank Analytics Dashboard (Complete AOL Suite)",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------
# Data Loading Helpers
# ---------------------------------------------------------
def resolve_path(filename, folder):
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
def load_csv(filename, index_col=None):
    path = resolve_path(filename, "outputs")
    if path is None:
        alt = filename.replace(".csv", " (1).csv")
        path = resolve_path(alt, "outputs")
    if path is None:
        return None
    return pd.read_csv(path, index_col=index_col)

@st.cache_data
def compute_efficient_frontier(ret_matrix, n_portfolios=4000, risk_free_rate=0.065):
    rng = np.random.default_rng(42)
    mean_ret = ret_matrix.mean().values
    cov_mat = ret_matrix.cov().values
    n_assets = len(ret_matrix.columns)

    results = np.zeros((n_portfolios, 3))
    weights_list = []

    for i in range(n_portfolios):
        w = rng.random(n_assets)
        w /= w.sum()
        p_ret = np.dot(w, mean_ret)
        p_vol = np.sqrt(np.dot(w.T, np.dot(cov_mat, w)))
        sharpe = (p_ret - risk_free_rate) / p_vol if p_vol > 0 else 0.0
        results[i] = [p_ret, p_vol, sharpe]
        weights_list.append(w)

    ef_df = pd.DataFrame(results, columns=["Return", "Volatility", "Sharpe"])
    weights_df = pd.DataFrame(weights_list, columns=ret_matrix.columns)
    return ef_df, weights_df, ef_df["Sharpe"].idxmax(), ef_df["Volatility"].idxmin()


BANK_TICKERS = {
    "DCB bank": "DCBBANK.NS",
    "DCB Bank": "DCBBANK.NS",
    "Dhanlaxmi Bank Limited": "DHANBANK.NS",
    "Federal Bank": "FEDERALBNK.NS",
    "Karnataka Bank": "KTKBANK.NS",
    "Punjab National Bank": "PNB.NS",
    "Punjab and Sindh Bank": "PSB.NS",
}

@st.cache_data(ttl=3600)
def fetch_live_bank_signals(ticker, period="1y", vol_mult=0.8, use_filters=True):
    """Fetch daily OHLCV via yfinance and compute 26 MA, MACD (12,26,9), RSI (14), Volume (20 MA) signals."""
    try:
        import yfinance as yf
        raw = yf.download(ticker, period=period, interval="1d", auto_adjust=True, progress=False)
        if raw is None or raw.empty:
            return None
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        d = raw.dropna().copy()
        d["MA_26"] = d["Close"].rolling(window=26).mean()
        ema_12 = d["Close"].ewm(span=12, adjust=False).mean()
        ema_26 = d["Close"].ewm(span=26, adjust=False).mean()
        d["MACD"] = ema_12 - ema_26
        d["MACD_Signal"] = d["MACD"].ewm(span=9, adjust=False).mean()
        d["MACD_Hist"] = d["MACD"] - d["MACD_Signal"]

        delta = d["Close"].diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.ewm(com=13, min_periods=14).mean()
        avg_loss = loss.ewm(com=13, min_periods=14).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        d["RSI"] = 100 - (100 / (1 + rs))
        d["Vol_MA_20"] = d["Volume"].rolling(window=20).mean()

        down_up = (d["Close"].shift(1) <= d["MA_26"].shift(1)) & (d["Close"] > d["MA_26"])
        up_down = (d["Close"].shift(1) >= d["MA_26"].shift(1)) & (d["Close"] < d["MA_26"])

        d["Signal"] = 0
        if use_filters:
            bull = (d["MACD"] > d["MACD_Signal"]) & (d["RSI"] < 70) & (d["Volume"] > d["Vol_MA_20"] * vol_mult)
            bear = (d["MACD"] < d["MACD_Signal"]) & (d["RSI"] > 30) & (d["Volume"] > d["Vol_MA_20"] * vol_mult)
            d.loc[down_up & bull, "Signal"] = 1
            d.loc[up_down & bear, "Signal"] = -1
        else:
            d.loc[down_up, "Signal"] = 1
            d.loc[up_down, "Signal"] = -1
        return d
    except Exception:
        return None

df = load_raw_data()
bank_scores = load_csv("bank_scores.csv")
chaid_nodes = load_csv("course_chaid_nodes.csv")
logodds = load_csv("course_logodds.csv")
garch = load_csv("garch_summary.csv")
ml_metrics = load_csv("ml_metrics.csv")
rebalancing = load_csv("rebalancing.csv")
strategy_comp = load_csv("strategy_comparison.csv")
# New syllabus-aligned CSVs
youden_df = load_csv("youden_index.csv")
gain_lift_df = load_csv("gain_lift_chart.csv")
fi_df = load_csv("feature_importance.csv")
cm_df = load_csv("confusion_matrix_summary.csv")
markov_df = load_csv("markov_chain.csv", index_col=0)
gp_df = load_csv("goal_programming.csv")
dlm_df = load_csv("distributed_lag_model.csv")
corr_df = load_csv("bank_correlation_matrix.csv", index_col=0)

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
        "Econometrics & Markov Chain",
        "Portfolio, Frontier & Drawdown",
        "Algo Trading & Capital Sim",
        "Recommendations & Limitations",
        "Raw Data Explorer",
    ],
)

if df is not None:
    all_banks = sorted(df["Bank"].unique().tolist())
    selected_banks = st.sidebar.multiselect("Filter Banks", all_banks, default=all_banks)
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
    all_banks = []
    selected_banks = []
    df_filt = None

st.sidebar.markdown("---")
st.sidebar.info("Aligned with **SBM-NMIMS Financial Analytics (AOL)** Teaching Plan")

# ---------------------------------------------------------
# Page 1: Overview & Scorecard
# ---------------------------------------------------------
if page == "Overview & Scorecard":
    st.title("Indian Bank Analytics Dashboard")
    st.markdown(
        "End-to-end empirical, statistical, machine learning, econometric, portfolio optimization, "
        "and algorithmic trading analysis of **6 Indian banks (FY2016-17 to FY2025-26)**."
    )

    if df_filt is not None and not df_filt.empty:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Banks Selected", f"{df_filt['Bank'].nunique()}")
        c2.metric("Observations", f"{len(df_filt)}")
        c3.metric("Avg ROA (%)", f"{df_filt['ROA (%)'].mean() * 100:.2f}%")
        c4.metric("Avg GNPA (%)", f"{df_filt['GNPA (%)'].mean() * 100:.2f}%")

    if bank_scores is not None:
        st.subheader("Composite Fundamental Ranking (Z-Score)")
        bs_filt = bank_scores[bank_scores["Bank"].isin(selected_banks)].sort_values("Composite_Score", ascending=True)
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
            - **Top Fundamental Performers:** DCB Bank (`+0.951`), Federal Bank (`+0.662`), Karnataka Bank (`+0.536`).
            - **Best ML Model:** Gradient Boosting (**ROC AUC: 0.918**, **F1: 0.875**, **Recall: 1.000**).
            - **Youden's Index Optimal Cut-off (LR):** Threshold `0.562` (`J = 0.429`).
            - **Class Balance:** Target is 50/50 balanced (27 Up vs 27 Down) — SMOTE is not required.
            """
        )
    with col_b:
        st.markdown(
            """
            - **Goal Programming Portfolio:** Return `20.62%`, Volatility `34.78%`, Avg CRAR `15.78%`.
            - **Markov Steady State:** `50.8%` Up (Bull) vs. `49.2%` Down (Bear).
            - **Annual Rebalancing:** `+180.39%` total return (`10.86%` CAGR) vs. Buy & Hold `+138.05%` (`9.06%` CAGR).
            - **Top Algo Strategy:** `SMA_Trend` (mean return `+187.60%`, mean Sharpe `0.62`, profitable on all 6 banks).
            """
        )

# ---------------------------------------------------------
# Page 2: Fundamental Trends
# ---------------------------------------------------------
elif page == "Fundamental Trends":
    st.title("Fundamental Bank Trends (FY2016-17 to FY2025-26)")
    if df_filt is None or df_filt.empty:
        st.error("Could not load `data/Grp8_Madhav.xlsx`.")
    else:
        metric_options = [
            "ROA (%)", "ROE (%)", "NIM (%)", "GNPA (%)", "NNPA (%)",
            "CRAR (%)", "Cost-to-Income (%)", "Loan-to-Deposit (%)",
            "LCR (%)", "P/B (x)", "Annual Stock Return (%)", "Stock Volatility (%)"
        ]
        avail_metrics = [m for m in metric_options if m in df_filt.columns]
        selected_metric = st.selectbox("Select Metric to Visualize", avail_metrics, index=0)

        plot_df = df_filt.copy()
        if "(%)" in selected_metric:
            plot_df[selected_metric] = plot_df[selected_metric] * 100.0

        fig = px.line(
            plot_df, x="FY_Start", y=selected_metric, color="Bank", markers=True,
            title=f"{selected_metric} Trend by Bank", labels={"FY_Start": "Fiscal Year Start"},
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
    banks_display = ", ".join(selected_banks) if selected_banks else "All 6 Banks"
    st.info(
        f"**Banks Included in Pooled Modeling (54 lag-1 observations across 6 banks):** {banks_display}  \n"
        "*Target class balance: 27 Up (50.0%) / 27 Down (50.0%) — perfectly balanced, so SMOTE oversampling is not required.*"
    )

    if df_filt is not None and not df_filt.empty:
        st.subheader("Bank-Level Return Direction & Volatility Profile")
        b_stats = df_filt.copy()
        b_stats["Pos_Year"] = (b_stats["Annual Stock Return (%)"] > 0).astype(int)
        bank_model_summary = (
            b_stats.groupby("Bank")
            .agg(
                Observations=("Fiscal Year", "count"),
                Positive_Years=("Pos_Year", "sum"),
                Positive_Rate_Pct=("Pos_Year", lambda s: s.mean() * 100.0),
                Mean_Annual_Return_Pct=("Annual Stock Return (%)", lambda s: s.mean() * 100.0),
                Annual_Return_Std_Pct=("Annual Stock Return (%)", lambda s: s.std() * 100.0),
            )
            .reset_index()
            .sort_values("Positive_Rate_Pct", ascending=False)
        )
        st.dataframe(
            bank_model_summary.style.format({
                "Positive_Rate_Pct": "{:.1f}%",
                "Mean_Annual_Return_Pct": "{:+.2f}%",
                "Annual_Return_Std_Pct": "{:.2f}%",
            }),
            use_container_width=True,
        )

    if ml_metrics is not None:
        st.subheader("ML Model Comparison (Pooled Across All 6 Banks)")
        melted = ml_metrics.melt(id_vars="Model", var_name="Metric", value_name="Score")
        fig_ml = px.bar(
            melted, x="Metric", y="Score", color="Model", barmode="group",
            text=melted["Score"].round(2), title="Classification Performance Across Models",
        )
        fig_ml.update_layout(height=390, yaxis_range=[0, 1.12])
        st.plotly_chart(fig_ml, use_container_width=True)

    # Confusion Matrix & Specificity Summary
    if cm_df is not None:
        st.subheader("Confusion Matrix & Specificity Breakdown")
        st.dataframe(
            cm_df.style.format({
                "Sensitivity_Recall": "{:.3f}", "Specificity": "{:.3f}",
                "Accuracy": "{:.3f}", "F1": "{:.3f}", "ROC_AUC": "{:.3f}"
            }),
            use_container_width=True,
        )

    # ROC Curve, Youden's Index & Gain/Lift Charts (Session 5)
    c_roc, c_y, c_gl = st.columns(3)
    with c_roc:
        if youden_df is not None and "FPR" in youden_df.columns and "Sensitivity_TPR" in youden_df.columns:
            st.subheader("ROC Curve (Logistic Regression)")
            roc_plot = youden_df.sort_values(["FPR", "Sensitivity_TPR"]).copy()
            auc_val = 0.776
            if ml_metrics is not None and "ROC_AUC" in ml_metrics.columns:
                lr_row = ml_metrics[ml_metrics["Model"].str.contains("Logistic", case=False, na=False)]
                if not lr_row.empty:
                    auc_val = float(lr_row["ROC_AUC"].iloc[0])
            fig_roc = go.Figure()
            fig_roc.add_trace(
                go.Scatter(
                    x=roc_plot["FPR"],
                    y=roc_plot["Sensitivity_TPR"],
                    mode="lines+markers",
                    name=f"LR ROC (AUC = {auc_val:.3f})",
                    line=dict(color="#1f77b4", width=2.5),
                )
            )
            fig_roc.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Random Baseline",
                    line=dict(color="gray", dash="dash"),
                )
            )
            fig_roc.update_layout(
                height=340,
                xaxis_title="False Positive Rate (1 - Specificity)",
                yaxis_title="True Positive Rate (Sensitivity)",
                title=f"ROC Curve (AUC = {auc_val:.3f})",
                legend=dict(orientation="h", yanchor="bottom", y=-0.35, xanchor="center", x=0.5),
            )
            st.plotly_chart(fig_roc, use_container_width=True)
    # Youden's Index & Gain/Lift Charts (Session 5)
    with c_y:
        if youden_df is not None:
            st.subheader("Youden's Index (Optimal Cut-off)")
            best_row = youden_df.loc[youden_df["Youden_J"].idxmax()]
            st.caption(
                f"Best Threshold: **{best_row['Threshold']:.3f}** | Youden's J: **{best_row['Youden_J']:.3f}** "
                f"(Sensitivity: {best_row['Sensitivity_TPR']:.3f}, Specificity: {best_row['Specificity_TNR']:.3f})"
            )
            fig_y = px.line(
                youden_df[youden_df["Threshold"] <= 1.0],
                x="Threshold", y=["Sensitivity_TPR", "Specificity_TNR", "Youden_J"],
                markers=True, title="Sensitivity, Specificity & Youden's J vs Threshold",
            )
            fig_y.update_layout(height=340, legend_title="")
            st.plotly_chart(fig_y, use_container_width=True)
    with c_gl:
        if gain_lift_df is not None:
            st.subheader("Cumulative Gain & Lift Chart")
            fig_gl = px.line(
                gain_lift_df, x="Pct_Population", y="Gain_Pct", markers=True,
                title="Cumulative Gain Curve (Logistic Regression)",
                labels={"Pct_Population": "% Population Targeted", "Gain_Pct": "% Positives Captured"},
            )
            fig_gl.add_trace(go.Scatter(x=[0, 100], y=[0, 100], mode="lines", name="Random Baseline", line=dict(dash="dash", color="gray")))
            fig_gl.update_layout(height=340)
            st.plotly_chart(fig_gl, use_container_width=True)

    # Variable Importance (Session 8-9)
    if fi_df is not None:
        st.subheader("Variable Importance (Random Forest & Gradient Boosting)")
        fi_m = fi_df.melt(id_vars="Feature", var_name="Model", value_name="Importance")
        fig_fi = px.bar(
            fi_m, x="Importance", y="Feature", color="Model", barmode="group",
            orientation="h", title="Lag-1 Feature Importance Comparison",
        )
        fig_fi.update_layout(height=420, yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig_fi, use_container_width=True)

    # CHAID & GARCH
    col1, col2 = st.columns(2)
    with col1:
        if chaid_nodes is not None:
            st.subheader("CHAID Decision Tree Nodes")
            cn = chaid_nodes.copy()
            cn["Label"] = cn.apply(lambda r: f"Node {int(r['Node_ID'])} (d={int(r['Depth'])}, n={int(r['N'])})", axis=1)
            cn["Pos_Rate_Pct"] = cn["Pos_Rate"] * 100.0
            fig_chaid = px.bar(
                cn, x="Label", y="Pos_Rate_Pct", color="Pos_Rate_Pct",
                color_continuous_scale="RdBu", text=cn["Pos_Rate_Pct"].apply(lambda x: f"{x:.1f}%"),
                title="Positive Return Rate (%) by Node",
            )
            fig_chaid.add_hline(y=50, line_dash="dash", line_color="gray", annotation_text="Baseline (50%)")
            fig_chaid.update_layout(height=350, coloraxis_showscale=False, yaxis_title="Positive Rate (%)", xaxis_title="")
            st.plotly_chart(fig_chaid, use_container_width=True)
    with col2:
        if garch is not None:
            st.subheader("GARCH(1,1) Volatility Model")
            st.dataframe(garch.style.format({"Value": "{:.4f}", "P_Value": "{:.4f}"}), use_container_width=True)
            gp = garch[garch["Parameter"].isin(["alpha[1]", "beta[1]"])]
            if not gp.empty:
                fig_g = px.bar(gp, x="Parameter", y="Value", text=gp["Value"].round(4), title="GARCH(1,1) Persistence Parameters")
                fig_g.update_layout(height=270, yaxis_range=[0, 1.0])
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
                    x=sub["Log_Odds_Coef"], y=sub["Feature"], mode="markers", name=grp,
                    marker=dict(color=clr, size=10),
                    error_x=dict(type="data", array=sub["CI_95"], color="gray", thickness=1.5),
                )
            )
        fig_lo.add_vline(x=0, line_dash="dash", line_color="red")
        fig_lo.update_layout(height=440, xaxis_title="Log-Odds Coefficient (± 1.96 SE)", yaxis_title="")
        st.plotly_chart(fig_lo, use_container_width=True)

# ---------------------------------------------------------
# Page 4: Econometrics & Markov Chain (Sessions 11-14)
# ---------------------------------------------------------
elif page == "Econometrics & Markov Chain":
    st.title("Dynamic Econometrics & Markov Chain Regimes")

    if dlm_df is not None:
        st.subheader("Distributed-Lag Model (Koyck Transformation)")
        st.latex(r"Return_t = \alpha + \beta_0 ROA_t + \beta_1 ROA_{t-1} + \lambda Return_{t-1} + \varepsilon_t")
        lam_row = dlm_df[dlm_df["Variable"] == "Return_lag1"]
        roa_row = dlm_df[dlm_df["Variable"] == "ROA (%)"]
        if not lam_row.empty and not roa_row.empty:
            lam_val = float(lam_row["Coefficient"].iloc[0])
            sr_val = float(roa_row["Coefficient"].iloc[0])
            lam_abs = min(max(abs(lam_val), 0.0), 0.99)
            mean_lag = lam_abs / (1.0 - lam_abs)
            lr_val = sr_val / (1.0 - lam_val) if (1.0 - lam_val) != 0 else np.nan
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Lambda (λ)", f"{lam_val:.4f}")
            m2.metric("Mean Lag (years)", f"{mean_lag:.3f}")
            m3.metric("Short-Run ROA Coef", f"{sr_val:.2f}")
            m4.metric("Long-Run ROA Multiplier", f"{lr_val:.2f}")
        st.dataframe(
            dlm_df.style.format({"Coefficient": "{:.4f}", "Std_Err": "{:.4f}", "t_Stat": "{:.3f}", "P_Value": "{:.4f}"}),
            use_container_width=True,
        )

    if markov_df is not None:
        st.subheader("Markov Chain State Transition Matrix (Up / Down Years)")
        st.markdown("Transition probabilities between **Down (Bear)** and **Up (Bull)** return years across all 6 banks:")
        prob_cols = [c for c in markov_df.columns if c != "Steady_State_Prob"]
        c1, c2 = st.columns(2)
        with c1:
            fig_mc = px.imshow(
                markov_df[prob_cols].round(3), text_auto=True,
                color_continuous_scale="Blues", title="Transition Probability Heatmap", aspect="auto",
            )
            fig_mc.update_layout(height=320)
            st.plotly_chart(fig_mc, use_container_width=True)
        with c2:
            if "Steady_State_Prob" in markov_df.columns:
                ss = markov_df["Steady_State_Prob"].reset_index()
                ss.columns = ["State", "Probability"]
                fig_ss = px.bar(
                    ss, x="State", y="Probability", color="State",
                    text=ss["Probability"].apply(lambda x: f"{x*100:.1f}%"),
                    title="Long-Run Steady-State Probabilities",
                )
                fig_ss.update_layout(height=320, showlegend=False, yaxis_range=[0, 1.0])
                st.plotly_chart(fig_ss, use_container_width=True)
        st.dataframe(markov_df.style.format("{:.3f}"), use_container_width=True)

# ---------------------------------------------------------
# Page 5: Portfolio, Efficient Frontier, Goal Programming & Drawdown
# ---------------------------------------------------------
elif page == "Portfolio, Frontier & Drawdown":
    st.title("Portfolio Optimization, Goal Programming & Drawdown")

    # 1. Efficient Frontier
    if df_filt is not None and df_filt["Bank"].nunique() >= 2:
        st.subheader("Efficient Frontier (Monte Carlo Simulation)")
        c_rf, c_np = st.columns(2)
        with c_rf:
            rf_pct = st.slider("Risk-Free Rate (%)", 0.0, 12.0, 6.5, 0.5)
        with c_np:
            n_ports = st.select_slider("Simulated Portfolios", options=[1000, 2500, 4000, 6000], value=4000)

        ret_matrix = df_filt.pivot(index="FY_Start", columns="Bank", values="Annual Stock Return (%)").dropna()
        if len(ret_matrix) >= 3 and ret_matrix.shape[1] >= 2:
            ef_df, weights_df, max_sh_idx, min_vol_idx = compute_efficient_frontier(
                ret_matrix, n_portfolios=n_ports, risk_free_rate=rf_pct / 100.0
            )
            ef_plot = ef_df.copy()
            ef_plot["Return (%)"] = ef_plot["Return"] * 100.0
            ef_plot["Volatility (%)"] = ef_plot["Volatility"] * 100.0

            fig_ef = px.scatter(
                ef_plot, x="Volatility (%)", y="Return (%)", color="Sharpe",
                color_continuous_scale="Viridis", opacity=0.65,
                title=f"Efficient Frontier ({n_ports:,} Portfolios • Risk-Free Rate {rf_pct:.1f}%)",
            )
            fig_ef.add_trace(go.Scatter(
                x=[ef_plot.loc[max_sh_idx, "Volatility (%)"]], y=[ef_plot.loc[max_sh_idx, "Return (%)"]],
                mode="markers+text", name="Max Sharpe", text=["Max Sharpe"], textposition="top center",
                marker=dict(color="red", size=14, symbol="star"),
            ))
            fig_ef.add_trace(go.Scatter(
                x=[ef_plot.loc[min_vol_idx, "Volatility (%)"]], y=[ef_plot.loc[min_vol_idx, "Return (%)"]],
                mode="markers+text", name="Min Volatility", text=["Min Vol"], textposition="bottom center",
                marker=dict(color="cyan", size=12, symbol="diamond"),
            ))
            fig_ef.update_layout(height=460)
            st.plotly_chart(fig_ef, use_container_width=True)

            wc1, wc2 = st.columns(2)
            with wc1:
                st.markdown(f"**Max Sharpe:** Return `{ef_plot.loc[max_sh_idx, 'Return (%)']:.2f}%` | Vol `{ef_plot.loc[max_sh_idx, 'Volatility (%)']:.2f}%` | Sharpe `{ef_plot.loc[max_sh_idx, 'Sharpe']:.2f}`")
                st.dataframe((weights_df.loc[max_sh_idx] * 100).round(2).to_frame("Weight (%)"), use_container_width=True)
            with wc2:
                st.markdown(f"**Min Vol:** Return `{ef_plot.loc[min_vol_idx, 'Return (%)']:.2f}%` | Vol `{ef_plot.loc[min_vol_idx, 'Volatility (%)']:.2f}%` | Sharpe `{ef_plot.loc[min_vol_idx, 'Sharpe']:.2f}`")
                st.dataframe((weights_df.loc[min_vol_idx] * 100).round(2).to_frame("Weight (%)"), use_container_width=True)

    # 2. Goal Programming & Correlation Matrix
    gc1, gc2 = st.columns(2)
    with gc1:
        if gp_df is not None:
            st.subheader("Goal Programming Allocation")
            st.caption("Targets: Return ≥ 15% | Vol ≤ 35% | CRAR ≥ 14% (Achieved: **20.62%** Ret, **34.78%** Vol, **15.78%** CRAR)")
            fig_gp = px.pie(gp_df, values="Optimal_Weight_Pct", names="Bank", title="Optimal Goal Programming Weights (%)")
            fig_gp.update_layout(height=360)
            st.plotly_chart(fig_gp, use_container_width=True)
            st.dataframe(gp_df, use_container_width=True)
    with gc2:
        if corr_df is not None:
            st.subheader("6×6 Bank Stock Return Correlation Matrix")
            fig_c = px.imshow(
                corr_df, text_auto=True, color_continuous_scale="RdBu", zmin=-1, zmax=1,
                title="Annual Return Correlation Heatmap", aspect="auto",
            )
            fig_c.update_layout(height=420)
            st.plotly_chart(fig_c, use_container_width=True)

    # 3. Equity Curve & Drawdown Chart
    if df_filt is not None and not df_filt.empty:
        st.subheader("Equity Curve & Drawdown Chart (Annual Compounding)")
        ret_piv = df_filt.pivot(index="FY_Start", columns="Bank", values="Annual Stock Return (%)").sort_index().fillna(0.0)
        eq_df = (1.0 + ret_piv).cumprod() * 100.0
        eq_df["Equal-Weight Portfolio"] = (1.0 + ret_piv.mean(axis=1)).cumprod() * 100.0
        dd_df = (eq_df / eq_df.cummax() - 1.0) * 100.0

        d1, d2 = st.columns(2)
        with d1:
            fig_eq = px.line(
                eq_df.reset_index().melt(id_vars="FY_Start", var_name="Series", value_name="Value"),
                x="FY_Start", y="Value", color="Series", markers=True, title="Cumulative Growth (Base = 100)",
            )
            fig_eq.update_layout(height=380, hovermode="x unified")
            st.plotly_chart(fig_eq, use_container_width=True)
        with d2:
            fig_dd = px.area(
                dd_df.reset_index().melt(id_vars="FY_Start", var_name="Series", value_name="Drawdown (%)"),
                x="FY_Start", y="Drawdown (%)", color="Series", title="Drawdown (%) from Peak",
            )
            fig_dd.update_layout(height=380, hovermode="x unified")
            st.plotly_chart(fig_dd, use_container_width=True)

        st.dataframe(dd_df.min().round(2).to_frame("Max Drawdown (%)").sort_values("Max Drawdown (%)").style.format("{:.2f}%"), use_container_width=True)

    if rebalancing is not None:
        st.subheader("Annual Rebalanced vs. Buy and Hold (Base = 100)")
        r1, r2 = st.columns(2)
        with r1:
            st.plotly_chart(px.bar(rebalancing, x="Strategy", y="Final_Value_100", color="Strategy", text=rebalancing["Final_Value_100"].round(2), title="Final Portfolio Value").update_layout(height=320, showlegend=False), use_container_width=True)
        with r2:
            st.plotly_chart(px.bar(rebalancing, x="Strategy", y="CAGR_Pct", color="Strategy", text=rebalancing["CAGR_Pct"].apply(lambda x: f"{x:.2f}%"), title="CAGR (%)").update_layout(height=320, showlegend=False), use_container_width=True)

# ---------------------------------------------------------
# Page 6: Algo Trading & Capital Simulation
# ---------------------------------------------------------
elif page == "Algo Trading & Capital Sim":
    st.title("Algorithmic Trading & Capital Simulation")
    if strategy_comp is not None:
        sc_filt = strategy_comp[strategy_comp["Bank"].isin(selected_banks)].copy()

        sim_c1, sim_c2 = st.columns(2)
        with sim_c1:
            initial_capital = st.number_input("Initial Capital per Bank (₹)", min_value=1000, max_value=100_000_000, value=100_000, step=10_000)
        with sim_c2:
            sim_bank = st.selectbox("Focus Bank for Capital Comparison", options=["All Selected Banks (Equal-Weight)"] + sorted(sc_filt["Bank"].unique().tolist()))

        sc_filt["Final_Capital"] = initial_capital * (1.0 + sc_filt["Cum_Return_Pct"] / 100.0)
        sc_filt["Profit_Loss"] = sc_filt["Final_Capital"] - initial_capital

        if sim_bank == "All Selected Banks (Equal-Weight)":
            n_b = sc_filt["Bank"].nunique()
            total_init = initial_capital * n_b
            cap_summary = sc_filt.groupby("Strategy", as_index=False).agg(Final_Capital=("Final_Capital", "sum"), Avg_Return_Pct=("Cum_Return_Pct", "mean"), Mean_Sharpe=("Sharpe", "mean"))
            cap_summary["Initial_Capital"] = total_init
            cap_summary["Profit_Loss"] = cap_summary["Final_Capital"] - total_init
            title_label = f"Total Portfolio Value (Initial: ₹{total_init:,.0f} across {n_b} banks)"
        else:
            cap_summary = sc_filt[sc_filt["Bank"] == sim_bank][["Strategy", "Final_Capital", "Profit_Loss", "Cum_Return_Pct", "Sharpe"]].rename(columns={"Cum_Return_Pct": "Avg_Return_Pct", "Sharpe": "Mean_Sharpe"})
            cap_summary["Initial_Capital"] = initial_capital
            title_label = f"{sim_bank} — Final Capital (Initial: ₹{initial_capital:,.0f})"

        cap_summary = cap_summary.sort_values("Final_Capital", ascending=False)
        bh_row = cap_summary[cap_summary["Strategy"] == "Buy_And_Hold"]
        best_row = cap_summary.iloc[0]

        k1, k2, k3 = st.columns(3)
        k1.metric("Best Strategy", f"{best_row['Strategy']}", f"₹{best_row['Profit_Loss']:+,.0f}")
        k2.metric("Best Final Capital", f"₹{best_row['Final_Capital']:,.0f}", f"{best_row['Avg_Return_Pct']:+.2f}%")
        if not bh_row.empty:
            k3.metric("Buy & Hold Final Capital", f"₹{bh_row.iloc[0]['Final_Capital']:,.0f}", f"{bh_row.iloc[0]['Avg_Return_Pct']:+.2f}%")

        fig_cap = px.bar(cap_summary, x="Strategy", y="Final_Capital", color="Strategy", text=cap_summary["Final_Capital"].apply(lambda x: f"₹{x:,.0f}"), title=title_label)
        fig_cap.add_hline(y=float(cap_summary["Initial_Capital"].iloc[0]), line_dash="dash", line_color="gray", annotation_text="Initial Capital")
        fig_cap.update_layout(height=380, showlegend=False, yaxis_title="Final Capital (₹)")
        st.plotly_chart(fig_cap, use_container_width=True)

        st.dataframe(cap_summary[["Strategy", "Initial_Capital", "Final_Capital", "Profit_Loss", "Avg_Return_Pct", "Mean_Sharpe"]].style.format({"Initial_Capital": "₹{:,.0f}", "Final_Capital": "₹{:,.0f}", "Profit_Loss": "₹{:+,.0f}", "Avg_Return_Pct": "{:+.2f}%", "Mean_Sharpe": "{:.2f}"}), use_container_width=True)

        piv_ret = sc_filt.pivot(index="Bank", columns="Strategy", values="Cum_Return_Pct")
        piv_shr = sc_filt.pivot(index="Bank", columns="Strategy", values="Sharpe")
        h1, h2 = st.columns(2)
        with h1:
            st.plotly_chart(px.imshow(piv_ret.round(1), text_auto=True, color_continuous_scale="RdYlGn", title="Cumulative Return (%) Heatmap", aspect="auto").update_layout(height=380), use_container_width=True)
        with h2:
            st.plotly_chart(px.imshow(piv_shr.round(2), text_auto=True, color_continuous_scale="RdYlGn", title="Sharpe Ratio Heatmap", aspect="auto").update_layout(height=380), use_container_width=True)


    # --- Live 4-Panel Technical Indicator Strategy (26 MA + MACD + RSI + Volume) ---
    st.markdown("---")
    st.subheader("Live 4-Panel Algo Strategy: 26 MA + MACD + RSI + Volume")
    st.caption("Modeled directly on Session 17–18 (`9 Algorithmic Trading.pdf` & `Algo_Trading_AAP.ipynb`).")

    lc1, lc2, lc3, lc4 = st.columns([2, 1, 1, 1])
    with lc1:
        live_bank_name = st.selectbox(
            "Select Bank for Live Signals",
            options=["DCB Bank", "Dhanlaxmi Bank Limited", "Federal Bank", "Karnataka Bank", "Punjab National Bank", "Punjab and Sindh Bank"],
            index=2,
            key="live_algo_bank",
        )
    with lc2:
        live_period = st.selectbox("Lookback Period", ["6mo", "1y", "2y", "5y"], index=1, key="live_algo_period")
    with lc3:
        vol_mult = st.slider("Vol Filter (×20d MA)", 0.0, 1.5, 0.8, 0.1, key="live_vol_mult")
    with lc4:
        use_filters = st.checkbox("Apply MACD+RSI+Vol Filters", value=True, key="live_use_filters")

    ticker = BANK_TICKERS.get(live_bank_name, "FEDERALBNK.NS")
    sig_df = fetch_live_bank_signals(ticker, period=live_period, vol_mult=vol_mult, use_filters=use_filters)

    if sig_df is not None and not sig_df.empty:
        fig4 = make_subplots(
            rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.04,
            row_heights=[0.46, 0.18, 0.18, 0.18],
            subplot_titles=(
                f"{live_bank_name} ({ticker}) — Close Price & 26-Day MA",
                "MACD (12, 26) & Signal (9)",
                "RSI (14) — Overbought (70) / Oversold (30)",
                "Volume & 20-Day Volume MA",
            ),
        )
        # Panel 1: Price, 26 MA, Buy/Sell triangles
        fig4.add_trace(go.Scatter(x=sig_df.index, y=sig_df["Close"], name="Close Price", line=dict(color="#1f77b4", width=1.6)), row=1, col=1)
        fig4.add_trace(go.Scatter(x=sig_df.index, y=sig_df["MA_26"], name="26-Day MA", line=dict(color="#ff7f0e", width=1.5, dash="dash")), row=1, col=1)
        buys = sig_df[sig_df["Signal"] == 1]
        sells = sig_df[sig_df["Signal"] == -1]
        if not buys.empty:
            fig4.add_trace(go.Scatter(
                x=buys.index, y=buys["Close"] * 0.98, mode="markers", name="Buy (Down-Up Crossover)",
                marker=dict(symbol="triangle-up", color="green", size=12)
            ), row=1, col=1)
        if not sells.empty:
            fig4.add_trace(go.Scatter(
                x=sells.index, y=sells["Close"] * 1.02, mode="markers", name="Sell (Up-Down Crossover)",
                marker=dict(symbol="triangle-down", color="red", size=12)
            ), row=1, col=1)

        # Panel 2: MACD
        fig4.add_trace(go.Scatter(x=sig_df.index, y=sig_df["MACD"], name="MACD (12,26)", line=dict(color="blue", width=1.2)), row=2, col=1)
        fig4.add_trace(go.Scatter(x=sig_df.index, y=sig_df["MACD_Signal"], name="Signal (9)", line=dict(color="orange", width=1.2)), row=2, col=1)
        fig4.add_trace(go.Bar(x=sig_df.index, y=sig_df["MACD_Hist"], name="Histogram", marker_color="gray", opacity=0.4), row=2, col=1)

        # Panel 3: RSI
        fig4.add_trace(go.Scatter(x=sig_df.index, y=sig_df["RSI"], name="RSI (14)", line=dict(color="purple", width=1.2)), row=3, col=1)
        fig4.add_hline(y=70, line_dash="dash", line_color="red", row=3, col=1)
        fig4.add_hline(y=30, line_dash="dash", line_color="green", row=3, col=1)

        # Panel 4: Volume
        fig4.add_trace(go.Bar(x=sig_df.index, y=sig_df["Volume"], name="Daily Volume", marker_color="teal", opacity=0.45), row=4, col=1)
        fig4.add_trace(go.Scatter(x=sig_df.index, y=sig_df["Vol_MA_20"], name="20-Day Vol MA", line=dict(color="darkred", width=1.2)), row=4, col=1)

        fig4.update_layout(height=850, hovermode="x unified", legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
        st.plotly_chart(fig4, use_container_width=True)

        st.markdown(f"**Triggered Signals Summary — {live_bank_name} ({ticker})**")
        trig = sig_df[sig_df["Signal"] != 0][["Close", "MA_26", "MACD", "RSI", "Volume", "Signal"]].copy()
        if not trig.empty:
            trig["Action"] = np.where(trig["Signal"] == 1, "BUY (Down-Up)", "SELL (Up-Down)")
            st.dataframe(trig.style.format({"Close": "₹{:.2f}", "MA_26": "₹{:.2f}", "MACD": "{:+.3f}", "RSI": "{:.1f}", "Volume": "{:,.0f}"}), use_container_width=True)
        else:
            st.info("No multi-factor crossover signals triggered in this period. Try unchecking **Apply MACD+RSI+Vol Filters** or increasing the lookback period.")
    else:
        st.warning(f"Could not fetch live Yahoo Finance data for `{ticker}` right now. Please try again later or run `notebooks/Bank_Algo_Trading_26MA_MACD_RSI.ipynb` in Google Colab.")

# ---------------------------------------------------------
# Page 7: Recommendations & Limitations
# ---------------------------------------------------------
elif page == "Recommendations & Limitations":
    st.title("Investor Recommendations, Assumptions & Limitations")
    st.subheader("Actionable Investor Recommendations")
    st.markdown(
        """
        1. **Core Long-Term Compounders:** **Federal Bank** and **Karnataka Bank** offer strong fundamentals (`+0.662` and `+0.536` Z-score) paired with high Buy-and-Hold compounding (`+305.7%` and `+450.7%`).
        2. **Turnaround / Tactical Trading Picks:** **Punjab National Bank (PNB)** and **Punjab and Sindh Bank (PSB)** show sharp post-FY2020-21 asset quality recovery; pairing them with **`SMA_Trend`** significantly outperformed static Buy & Hold (`+378.1%`, Sharpe `0.95` on PNB).
        3. **Defensive Fundamental Pick:** **DCB Bank** leads the cohort on composite fundamental quality (`+0.951`), high NIM, and CRAR, making it a strong risk-averse anchor in diversified portfolios.
        """
    )
    st.subheader("Key Methodology Assumptions & Data Limitations")
    st.markdown(
        """
        - **Missing Value Imputation:** 1 missing value each in `Market Cap`, `P/B`, `Customer Complaints`, `Fraud Cases`, and `Fraud Amount` was imputed using bank-wise medians.
        - **Sample Size (Annual Panel):** `Grp8_Madhav.xlsx` contains 60 bank-year observations (54 after 1-year lagging). ML, GARCH(1,1), and Distributed-Lag results should be treated as directional indicators rather than guaranteed out-of-sample forecasts.
        - **SMOTE Not Required:** The binary return target is balanced at **27 Up (50.0%) / 27 Down (50.0%)**, so synthetic oversampling was intentionally omitted.
        - **Daily Macro DLM & Loan-Level Fraud:** External daily macroeconomic series (GDP, PPE, PCI) and individual loan-level credit records are outside this annual panel dataset.
        """
    )

# ---------------------------------------------------------
# Page 8: Raw Data Explorer
# ---------------------------------------------------------
elif page == "Raw Data Explorer":
    st.title("Raw Data Explorer")
    if df_filt is not None:
        st.dataframe(df_filt, use_container_width=True)
        st.download_button(
            label="Download Filtered Data as CSV",
            data=df_filt.to_csv(index=False).encode("utf-8"),
            file_name="filtered_bank_data.csv",
            mime="text/csv",
        )
    else:
        st.error("Raw dataset `Grp8_Madhav.xlsx` not found.")
