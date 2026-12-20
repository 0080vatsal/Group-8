# Bank Analytics — Empirical Analysis of 6 Indian Banks (FY2016-17 to FY2025-26)

End-to-end financial, statistical, machine learning, and algorithmic trading analysis of 6 Indian private and public sector banks over a balanced 10-year panel (**FY2016-17 to FY2025-26**), complete with an interactive **Streamlit** dashboard.

## Banks Covered
1. **DCB Bank**
2. **Dhanlaxmi Bank Limited**
3. **Federal Bank**
4. **Karnataka Bank**
5. **Punjab National Bank (PNB)**
6. **Punjab and Sindh Bank (PSB)**

## Repository Structure
```text
├── app.py                                      # Interactive Streamlit dashboard
├── requirements.txt                            # Python dependencies (includes streamlit & plotly)
├── .gitignore
├── README.md
├── data/
│   └── Grp8_Madhav.xlsx                        # Raw 10-year balanced panel dataset (60 rows × 24 cols)
├── notebooks/
│   └── BankAnalytics_Grp8_Madhav_v2.ipynb      # Complete end-to-end Google Colab / Jupyter notebook
├── outputs/
│   ├── bank_scores.csv                         # Composite Z-score fundamental bank rankings
│   ├── course_chaid_nodes.csv                  # CHAID decision tree node statistics
│   ├── course_logodds.csv                      # Logistic regression log-odds, SE, Z-stat, p-values, OR
│   ├── garch_summary.csv                       # GARCH(1,1) volatility model parameters
│   ├── ml_metrics.csv                          # ML model comparison (Accuracy, Precision, Recall, F1, ROC AUC)
│   ├── rebalancing.csv                         # Annual Rebalanced vs. Buy-and-Hold portfolio summary
│   └── strategy_comparison.csv                 # Algorithmic trading strategy returns & Sharpe ratios
└── reports/
    └── BankAnalytics_Grp8_Madhav_Report-v2.docx # Full step-by-step report with charts & interpretations
```

## Run the Streamlit Dashboard Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Upload all extracted contents of this repository to GitHub (keep `app.py` and `requirements.txt` in the root folder).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **Create app**, select your repository, set **Main file path** to `app.py`, and click **Deploy**.
