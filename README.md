# Spending Analysis

Exploratory analysis of simulated expense data using NumPy, Pandas, SciPy, Matplotlib and Seaborn.

![Spending dashboard](spending_report.png)

## What it does
- Simulates a year of 1,200 expense transactions across six categories
- Cleans and groups the data by month and category
- Fits a trend line to monthly spending
- Compares weekend and weekday spending with a t-test
- Flags unusually large transactions using z-scores
- Saves a four-panel dashboard: trend line, bar chart, box plot and heatmap

## Tech used
- Python
- NumPy
- Pandas
- SciPy
- Matplotlib
- Seaborn

## How to run
```bash
pip install -r requirements.txt
python spending_analysis.py
```
The script prints a summary in the terminal and saves `spending_report.png`.

## Note
The data is simulated, so the results are for practising analysis techniques and do not reflect real spending.
