import pandas as pd
import json

# Read sample data
df = pd.read_csv('sample_data.csv')
# Normalize names
for c in df.columns:
    df.rename(columns={c: c.strip()}, inplace=True)

# Columns
date_col = 'Date'
revenue_col = 'Revenue'
customers_col = 'Customers'
churn_col = 'Churn'

# Clean
df[date_col] = pd.to_datetime(df[date_col])
df = df.sort_values(date_col)
df_clean = df[[date_col, revenue_col, customers_col, churn_col]].copy()
df_clean.set_index(date_col, inplace=True)

# Resample with same logic as app.py
try:
    df_monthly = df_clean.resample('M').agg({
        revenue_col: 'sum',
        customers_col: 'last',
        churn_col: 'mean'
    })
except Exception:
    df_monthly = df_clean.groupby(pd.Grouper(freq='M')).agg({
        revenue_col: 'sum',
        customers_col: 'last',
        churn_col: 'mean'
    })

revenue_series = df_monthly[revenue_col].dropna()

# Forecasting block (deterministic fallback path)
forecast_periods = [6, 12]
results = {}
for period in forecast_periods:
    ts = revenue_series.astype(float)
    # Compute mean monthly growth
    pct_changes = ts.pct_change().dropna()
    mean_growth = float(pct_changes.mean()) if not pct_changes.empty else 0.0
    max_monthly = 0.20
    min_monthly = -0.50
    mean_growth = max(min(mean_growth, max_monthly), min_monthly)
    last_val = float(ts.iloc[-1])
    fv = []
    for _ in range(period):
        next_val = last_val * (1.0 + mean_growth)
        next_val = max(0.0, next_val)
        fv.append(next_val)
        last_val = next_val
    # dates
    last_date = revenue_series.index.max()
    dates = []
    for i in range(1, period + 1):
        next_date = last_date + pd.DateOffset(months=i)
        dates.append(next_date.strftime('%Y-%m-%d'))
    results[period] = {'dates': dates, 'values': fv, 'avg': sum(fv)/len(fv)}

print(json.dumps(results, indent=2))
