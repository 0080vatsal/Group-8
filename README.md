# Bank Analytics — Complete Financial Analytics Suite (FY2016-17 to FY2025-26)

End-to-end **Streamlit** dashboard and GitHub repository aligned with the **SBM-NMIMS Financial Analytics (AOL)** Teaching Plan covering **6 Indian banks**.

## Modules Included
- **Overview & Scorecard:** Composite Z-Score rankings & KPIs
- **Fundamental Trends:** Interactive ROA, ROE, NIM, GNPA, CRAR, P/B & return charts
- **ML & Statistical Models:** Gradient Boosting, Random Forest, Decision Tree, Logistic Regression, Confusion Matrix + Specificity, **Youden's Index**, **Gain & Lift Charts**, **Feature Importance**, CHAID, and GARCH(1,1)
- **Econometrics & Markov Chain:** **Koyck Distributed-Lag Model ($\lambda$ & Mean Lag)** and **Bull/Bear Markov Chain transition matrix & steady-state**
- **Portfolio, Frontier & Drawdown:** **Efficient Frontier**, **Goal Programming**, **6×6 Correlation Heatmap**, **Equity Curve & Drawdown Chart**, and Annual Rebalanced vs. Buy & Hold
- **Algo Trading & Capital Sim:** Interactive initial capital (₹) simulation comparing **Buy & Hold** vs. `SMA_Trend`, `Adaptive_Regime`, and `Mean_Reversion`
- **Recommendations & Limitations:** Investor recommendations, methodology assumptions, and data scope

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Extract and upload all contents to the root of your GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io), select your repository, set **Main file path** to `app.py`, and click **Deploy**.
