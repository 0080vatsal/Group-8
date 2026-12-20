# Bank Analytics — Complete Financial Analytics Suite (FY2016-17 to FY2025-26)

End-to-end **Streamlit** dashboard and GitHub repository aligned with the **SBM-NMIMS Financial Analytics (AOL)** Teaching Plan covering **6 Indian banks**, including live **26 MA + MACD + RSI + Volume** algorithmic trading modeled on Session 17–18.

## What's Inside
- `app.py` — 8-page interactive Streamlit dashboard with live `yfinance` 4-panel algo trading charts (Buy/Sell crossover triangles)
- `notebooks/Bank_Algo_Trading_26MA_MACD_RSI.ipynb` — Standalone Google Colab notebook running the exact 4-panel strategy for all 6 NSE banks
- `notebooks/BankAnalytics_Grp8_Madhav_v2.ipynb` — Full panel analytics notebook
- `data/Grp8_Madhav.xlsx` — Raw 10-year balanced panel dataset
- `outputs/*.csv` — All 15 analytical output CSVs
- `reports/BankAnalytics_Grp8_Madhav_Report-v2.docx` — Full step-by-step report

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
