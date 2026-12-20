import os
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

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
        alt = filename.replace(".csv", " (1).csv")
        path = resolve_path(alt, "outputs")
    if path is None:
        return None
    return pd.read_csv(path)

@st.cache_data
def compute_efficient_frontier(ret_matrix, n_portfolios=4000, risk_free_rate=0.065):
    """Monte Carlo Efficient Frontier from annual stock return matrix."""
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

    max_sharpe_idx = ef_df["Sharpe"].idxmax()
    min_vol_idx = ef_df["Volatility"].idxmin()

    return ef_df, weights_df, max_sharpe_idx, min_vol_idx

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
        "Portfolio, Frontier & Drawdown",
        "Algo Trading & Capital Sim",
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
    all_banks = []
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
        if "(%)" in selected_metric:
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

    # Clearly display the banks covered in pooled ML & statistical models
    banks_display = ", ".join(selected_banks) if selected_banks else "All 6 Banks"
    st.info(
        f"**Banks Included in Pooled Modeling (54 lag-1 observations across 6 banks):** {banks_display}  \n"
        "*Note: Model metrics, CHAID nodes, Logistic Regression log-odds, and GARCH(1,1) parameters are pooled across the full 6-bank panel.*"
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
            bank_model_summary.style.format(
                {
                    "Positive_Rate_Pct": "{:.1f}%",
                    "Mean_Annual_Return_Pct": "{:+.2f}%",
                    "Annual_Return_Std_Pct": "{:.2f}%",
                }
            ),
            use_container_width=True,
        )

    if ml_metrics is not None:
        st.subheader("ML Model Comparison (Pooled Across All 6 Banks)")
        melted = ml_metrics.melt(id_vars="Model", var_name="Metric", value_name="Score")
        fig_ml = px.bar(
            melted,
            x="Metric",
            y="Score",
            color="Model",
            barmode="group",
            text=melted["Score"].round(2),
            title="Classification Performance Across Models (Lag-1 Return Direction)",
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
# Page 4: Portfolio, Efficient Frontier & Drawdown
# ---------------------------------------------------------
elif page == "Portfolio, Frontier & Drawdown":
    st.title("Portfolio Optimization, Efficient Frontier & Drawdown")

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
                ef_plot,
                x="Volatility (%)",
                y="Return (%)",
                color="Sharpe",
                color_continuous_scale="Viridis",
                opacity=0.65,
                title=f"Efficient Frontier ({n_ports:,} Portfolios • Risk-Free Rate {rf_pct:.1f}%)",
            )
            # Highlight Max Sharpe
            fig_ef.add_trace(
                go.Scatter(
                    x=[ef_plot.loc[max_sh_idx, "Volatility (%)"]],
                    y=[ef_plot.loc[max_sh_idx, "Return (%)"]],
                    mode="markers+text",
                    name="Max Sharpe",
                    text=["Max Sharpe"],
                    textposition="top center",
                    marker=dict(color="red", size=14, symbol="star"),
                )
            )
            # Highlight Min Volatility
            fig_ef.add_trace(
                go.Scatter(
                    x=[ef_plot.loc[min_vol_idx, "Volatility (%)"]],
                    y=[ef_plot.loc[min_vol_idx, "Return (%)"]],
                    mode="markers+text",
                    name="Min Volatility",
                    text=["Min Vol"],
                    textposition="bottom center",
                    marker=dict(color="cyan", size=12, symbol="diamond"),
                )
            )
            fig_ef.update_layout(height=470)
            st.plotly_chart(fig_ef, use_container_width=True)

            wc1, wc2 = st.columns(2)
            with wc1:
                st.markdown(
                    f"**Max Sharpe Portfolio** — Return: `{ef_plot.loc[max_sh_idx, 'Return (%)']:.2f}%` | "
                    f"Vol: `{ef_plot.loc[max_sh_idx, 'Volatility (%)']:.2f}%` | "
                    f"Sharpe: `{ef_plot.loc[max_sh_idx, 'Sharpe']:.2f}`"
                )
                w_ms = (weights_df.loc[max_sh_idx] * 100).round(2).to_frame("Weight (%)")
                st.dataframe(w_ms, use_container_width=True)
            with wc2:
                st.markdown(
                    f"**Min Volatility Portfolio** — Return: `{ef_plot.loc[min_vol_idx, 'Return (%)']:.2f}%` | "
                    f"Vol: `{ef_plot.loc[min_vol_idx, 'Volatility (%)']:.2f}%` | "
                    f"Sharpe: `{ef_plot.loc[min_vol_idx, 'Sharpe']:.2f}`"
                )
                w_mv = (weights_df.loc[min_vol_idx] * 100).round(2).to_frame("Weight (%)")
                st.dataframe(w_mv, use_container_width=True)
        else:
            st.warning("Select at least 2 banks and 3 fiscal years to compute the Efficient Frontier.")

    # 2. Drawdown Chart & Equity Curve
    if df_filt is not None and not df_filt.empty:
        st.subheader("Equity Curve & Drawdown Chart (Annual Compounding)")
        ret_piv = df_filt.pivot(index="FY_Start", columns="Bank", values="Annual Stock Return (%)").sort_index().fillna(0.0)
        eq_df = (1.0 + ret_piv).cumprod() * 100.0
        eq_df["Equal-Weight Portfolio"] = (1.0 + ret_piv.mean(axis=1)).cumprod() * 100.0

        dd_df = (eq_df / eq_df.cummax() - 1.0) * 100.0

        eq_long = eq_df.reset_index().melt(id_vars="FY_Start", var_name="Series", value_name="Portfolio Value (Base=100)")
        dd_long = dd_df.reset_index().melt(id_vars="FY_Start", var_name="Series", value_name="Drawdown (%)")

        d1, d2 = st.columns(2)
        with d1:
            fig_eq = px.line(eq_long, x="FY_Start", y="Portfolio Value (Base=100)", color="Series", markers=True, title="Cumulative Growth (Base = 100)")
            fig_eq.update_layout(height=390, hovermode="x unified")
            st.plotly_chart(fig_eq, use_container_width=True)
        with d2:
            fig_dd = px.area(dd_long, x="FY_Start", y="Drawdown (%)", color="Series", title="Drawdown (%) from Peak")
            fig_dd.update_layout(height=390, hovermode="x unified")
            st.plotly_chart(fig_dd, use_container_width=True)

        max_dd = dd_df.min().round(2).to_frame("Max Drawdown (%)").sort_values("Max Drawdown (%)")
        st.dataframe(max_dd.style.format("{:.2f}%"), use_container_width=True)

    # 3. Annual Rebalanced vs Buy & Hold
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

# ---------------------------------------------------------
# Page 5: Algo Trading & Capital Simulation
# ---------------------------------------------------------
elif page == "Algo Trading & Capital Sim":
    st.title("Algorithmic Trading & Capital Simulation")

    if strategy_comp is not None:
        sc_filt = strategy_comp[strategy_comp["Bank"].isin(selected_banks)].copy()

        # Capital Simulation Controls
        st.subheader("Interactive Capital Simulation (Buy & Hold vs. Algo Strategies)")
        sim_c1, sim_c2 = st.columns(2)
        with sim_c1:
            initial_capital = st.number_input(
                "Initial Capital per Bank (₹)",
                min_value=1000,
                max_value=100_000_000,
                value=100_000,
                step=10_000,
            )
        with sim_c2:
            sim_bank = st.selectbox(
                "Focus Bank for Capital Comparison",
                options=["All Selected Banks (Equal-Weight)"] + sorted(sc_filt["Bank"].unique().tolist()),
            )

        sc_filt["Final_Capital"] = initial_capital * (1.0 + sc_filt["Cum_Return_Pct"] / 100.0)
        sc_filt["Profit_Loss"] = sc_filt["Final_Capital"] - initial_capital

        if sim_bank == "All Selected Banks (Equal-Weight)":
            n_b = sc_filt["Bank"].nunique()
            total_init = initial_capital * n_b
            cap_summary = (
                sc_filt.groupby("Strategy", as_index=False)
                .agg(
                    Final_Capital=("Final_Capital", "sum"),
                    Avg_Return_Pct=("Cum_Return_Pct", "mean"),
                    Mean_Sharpe=("Sharpe", "mean"),
                )
            )
            cap_summary["Initial_Capital"] = total_init
            cap_summary["Profit_Loss"] = cap_summary["Final_Capital"] - total_init
            title_label = f"Total Portfolio Value (Initial: ₹{total_init:,.0f} across {n_b} banks)"
        else:
            cap_summary = sc_filt[sc_filt["Bank"] == sim_bank][
                ["Strategy", "Final_Capital", "Profit_Loss", "Cum_Return_Pct", "Sharpe"]
            ].rename(columns={"Cum_Return_Pct": "Avg_Return_Pct", "Sharpe": "Mean_Sharpe"})
            cap_summary["Initial_Capital"] = initial_capital
            title_label = f"{sim_bank} — Final Capital (Initial: ₹{initial_capital:,.0f})"

        cap_summary = cap_summary.sort_values("Final_Capital", ascending=False)

        # Highlight Buy_And_Hold vs Best Algo KPIs
        bh_row = cap_summary[cap_summary["Strategy"] == "Buy_And_Hold"]
        best_row = cap_summary.iloc[0]
        k1, k2, k3 = st.columns(3)
        k1.metric("Best Strategy", f"{best_row['Strategy']}", f"₹{best_row['Profit_Loss']:+,.0f}")
        k2.metric("Best Final Capital", f"₹{best_row['Final_Capital']:,.0f}", f"{best_row['Avg_Return_Pct']:+.2f}%")
        if not bh_row.empty:
            bh_val = bh_row.iloc[0]
            k3.metric("Buy & Hold Final Capital", f"₹{bh_val['Final_Capital']:,.0f}", f"{bh_val['Avg_Return_Pct']:+.2f}%")

        fig_cap = px.bar(
            cap_summary,
            x="Strategy",
            y="Final_Capital",
            color="Strategy",
            text=cap_summary["Final_Capital"].apply(lambda x: f"₹{x:,.0f}"),
            title=title_label,
        )
        fig_cap.add_hline(
            y=float(cap_summary["Initial_Capital"].iloc[0]),
            line_dash="dash",
            line_color="gray",
            annotation_text="Initial Capital",
        )
        fig_cap.update_layout(height=390, showlegend=False, yaxis_title="Final Capital (₹)")
        st.plotly_chart(fig_cap, use_container_width=True)

        st.dataframe(
            cap_summary[["Strategy", "Initial_Capital", "Final_Capital", "Profit_Loss", "Avg_Return_Pct", "Mean_Sharpe"]].style.format(
                {
                    "Initial_Capital": "₹{:,.0f}",
                    "Final_Capital": "₹{:,.0f}",
                    "Profit_Loss": "₹{:+,.0f}",
                    "Avg_Return_Pct": "{:+.2f}%",
                    "Mean_Sharpe": "{:.2f}",
                }
            ),
            use_container_width=True,
        )

        # Heatmaps
        st.subheader("Return & Sharpe Ratio Heatmaps by Bank & Strategy")
        piv_ret = sc_filt.pivot(index="Bank", columns="Strategy", values="Cum_Return_Pct")
        piv_shr = sc_filt.pivot(index="Bank", columns="Strategy", values="Sharpe")

        h1, h2 = st.columns(2)
        with h1:
            fig_h1 = px.imshow(
                piv_ret.round(1),
                text_auto=True,
                color_continuous_scale="RdYlGn",
                title="Cumulative Return (%) by Bank & Strategy",
                aspect="auto",
            )
            fig_h1.update_layout(height=380)
            st.plotly_chart(fig_h1, use_container_width=True)
        with h2:
            fig_h2 = px.imshow(
                piv_shr.round(2),
                text_auto=True,
                color_continuous_scale="RdYlGn",
                title="Sharpe Ratio by Bank & Strategy",
                aspect="auto",
            )
            fig_h2.update_layout(height=380)
            st.plotly_chart(fig_h2, use_container_width=True)

        # Full per-bank capital table
        st.subheader("Detailed Capital Simulation Table (All Selected Banks)")
        st.dataframe(
            sc_filt[["Bank", "Strategy", "Cum_Return_Pct", "Final_Capital", "Profit_Loss", "Sharpe"]]
            .sort_values(["Bank", "Final_Capital"], ascending=[True, False])
            .style.format(
                {
                    "Cum_Return_Pct": "{:+.2f}%",
                    "Final_Capital": "₹{:,.0f}",
                    "Profit_Loss": "₹{:+,.0f}",
                    "Sharpe": "{:.2f}",
                }
            ),
            use_container_width=True,
        )

# ---------------------------------------------------------
# Page 6: Raw Data Explorer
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
