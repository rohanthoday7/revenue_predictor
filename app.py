from flask import Flask, render_template, request, jsonify
import pandas as pd
import json
from datetime import timedelta
try:
    from statsmodels.tsa.arima.model import ARIMA
except ImportError:
    ARIMA = None

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/analyze", methods=["POST"])
def analyze():
    # Get form data
    company_name = request.form["company_name"]
    industry = request.form["industry"]
    forecast_period = int(request.form["forecast_period"])

    # Get uploaded file
    file = request.files.get("csv_file")
    if file is None:
        return render_template("error.html", message="No file uploaded. Please upload a CSV file.")

    # Read CSV and normalize column names
    try:
        df = pd.read_csv(file)
    except Exception as e:
        return render_template("error.html", message=f"Failed to read CSV: {e}")

    if df.empty:
        return render_template("error.html", message="Uploaded CSV is empty.")

    # Normalize column names (strip) and ensure unique names to avoid duplicate-key issues
    original_columns = list(df.columns)
    norm_cols = {}
    seen = {}
    for c in original_columns:
        new = c.strip()
        if new in seen:
            # append a suffix to make the column name unique when collisions occur
            seen[new] += 1
            new_unique = f"{new}_{seen[new]}"
        else:
            seen[new] = 0
            new_unique = new
        norm_cols[c] = new_unique
    df.rename(columns=norm_cols, inplace=True)
    df.columns = [c.strip() for c in df.columns]

    # Helpers to find likely column names
    def find_col(key_words):
        for c in df.columns:
            low = c.lower()
            for kw in key_words:
                if kw in low:
                    return c
        return None

    date_col = find_col(["date"]) or df.columns[0]
    revenue_col = find_col(["revenue", "rev"]) 
    customers_col = find_col(["customers", "customer", "users"]) 
    churn_col = find_col(["churn"]) 

    missing = []
    if revenue_col is None:
        missing.append("Revenue")
    if customers_col is None:
        missing.append("Customers")
    if churn_col is None:
        missing.append("Customer_Churn")

    if missing:
        return render_template(
            "error.html",
            message=("Missing required columns: " + ", ".join(missing) + ".\n"
                     "Detected columns: " + ", ".join(df.columns))
        )

    # --- BASIC DATA CLEANING ---
    try:
        df[date_col] = pd.to_datetime(df[date_col])
    except Exception:
        # If parsing fails, try to coerce
        try:
            df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        except Exception:
            return render_template("error.html", message=f"Could not parse dates in column '{date_col}'")

    df = df.sort_values(date_col)
    # --- BASIC EDA ---
    # Build a cleaned dataframe with numeric columns and valid dates
    df_clean = df[[date_col, revenue_col, customers_col, churn_col]].copy()
    df_clean[date_col] = pd.to_datetime(df_clean[date_col], errors="coerce")
    df_clean[revenue_col] = pd.to_numeric(df_clean[revenue_col], errors="coerce")
    df_clean[customers_col] = pd.to_numeric(df_clean[customers_col], errors="coerce")
    df_clean[churn_col] = pd.to_numeric(df_clean[churn_col], errors="coerce")
    df_clean = df_clean.dropna(subset=[date_col])

    # Resample monthly on date index to produce a stable time series
    df_clean.set_index(date_col, inplace=True)
    try:
        # Aggregate appropriately: revenue should be summed over the month,
        # customers is taken as the last reported value for the month (active customers),
        # churn should be averaged (it's a rate/percentage, not a count).
        df_monthly = df_clean.resample('M').agg({
            revenue_col: 'sum',
            customers_col: 'last',
            churn_col: 'mean'
        })
    except Exception:
        # fallback to grouping by month (for very irregular indexes)
        df_monthly = df_clean.groupby(pd.Grouper(freq='M')).agg({
            revenue_col: 'sum',
            customers_col: 'last',
            churn_col: 'mean'
        })

    # Drop months without revenue data for forecasting, but keep customer/churn alignment
    revenue_series = df_monthly[revenue_col].dropna()
    customers_series = df_monthly[customers_col].reindex(revenue_series.index).fillna(0)
    churn_series = df_monthly[churn_col].reindex(revenue_series.index).dropna()

    total_revenue = float(revenue_series.sum()) if not revenue_series.empty else 0.0
    avg_revenue = float(revenue_series.mean()) if not revenue_series.empty else 0.0
    total_customers = int(customers_series.sum()) if not customers_series.empty else 0
    avg_churn = float(churn_series.mean()) if not churn_series.empty else float('nan')
    # If churn looks like a fraction (e.g., 0.02), convert to percent for messaging/formatting
    if not pd.isna(avg_churn) and abs(avg_churn) <= 1:
        avg_churn = avg_churn * 100.0

    # --- SIMPLE INSIGHTS ---
    insights = []

    if avg_churn is not None and not pd.isna(avg_churn) and avg_churn > 5:
        insights.append("Customer churn is high. Focus on retention strategies.")
    else:
        insights.append("Customer churn is under control.")

    # Determine revenue trend using the cleaned monthly revenue series
    if revenue_series.empty:
        return render_template("error.html", message="No valid numeric revenue values found in the uploaded CSV after resampling.")

    first_rev = revenue_series.iloc[0]
    last_rev = revenue_series.iloc[-1]
    if last_rev < first_rev:
        insights.append("Revenue shows a declining trend.")
    else:
        insights.append("Revenue trend is positive.")

    insights.append("Marketing spend impacts revenue performance.")

    # --- FORECASTING ---
    forecast_data = {}
    forecast_dates = []
    forecast_values = []
    
    try:
        # Use monthly index for forecasting; convert series to float
        ts = revenue_series.astype(float)

        # If there is almost no history, skip forecasting
        if len(ts) < 2:
            insights.append("Not enough revenue history to produce a forecast.")
            forecast_values = []
        else:
            # Prefer ARIMA when available and there is enough data
            if len(ts) >= 12 and ARIMA is not None:
                try:
                    model = ARIMA(ts, order=(1, 1, 1))
                    fitted_model = model.fit()
                    forecast = fitted_model.get_forecast(steps=forecast_period)
                    forecast_values = [max(0.0, float(v)) for v in forecast.predicted_mean.values]
                except Exception:
                    forecast_values = []

            # Deterministic fallback: mean monthly growth (robust to inf/NaN)
            if not forecast_values:
                pct_changes = ts.pct_change()
                # remove inf values and coerce non-numeric to NaN, then drop
                pct_changes = pd.to_numeric(pct_changes.replace([float('inf'), -float('inf')], pd.NA), errors='coerce').dropna()
                mean_growth = float(pct_changes.mean()) if not pct_changes.empty else 0.0

                # Cap growth to prevent unrealistic compounding
                max_monthly = 0.20
                min_monthly = -0.50
                mean_growth = max(min(mean_growth, max_monthly), min_monthly)

                last_val = float(ts.iloc[-1])
                fv = []
                for _ in range(forecast_period):
                    next_val = last_val * (1.0 + mean_growth)
                    next_val = max(0.0, float(next_val))
                    fv.append(next_val)
                    last_val = next_val
                forecast_values = fv

        # Generate forecast dates using the monthly period end from the resampled index
        last_date = revenue_series.index.max()
        for i in range(1, forecast_period + 1):
            next_date = last_date + pd.DateOffset(months=i)
            forecast_dates.append(next_date.strftime('%Y-%m-%d'))

        forecast_data = {
            'dates': forecast_dates,
            'values': [max(0.0, float(v)) for v in forecast_values],
            'avg': float(sum(forecast_values) / len(forecast_values)) if forecast_values else 0.0
        }
    except Exception as e:
        insights.append(f"Note: Forecast unavailable ({str(e)})")
        forecast_data = {'dates': [], 'values': [], 'avg': 0.0}

    # Prepare chart data for historical revenue using monthly resampled series
    chart_dates = [d.strftime('%Y-%m-%d') for d in revenue_series.index]
    chart_revenue = [float(v) for v in revenue_series.values]

    return render_template(
        "result.html",
        company_name=company_name,
        industry=industry,
        forecast_period=forecast_period,
        total_revenue=f"${total_revenue:,.0f}",
        avg_revenue=f"${avg_revenue:,.0f}",
        customers=int(total_customers),
        churn=f"{avg_churn:.2f}%",
        insights=insights,
        chart_dates=json.dumps(chart_dates),
        chart_revenue=json.dumps(chart_revenue),
        forecast_dates=json.dumps(forecast_data.get('dates', [])),
        forecast_values=json.dumps(forecast_data.get('values', [])),
        forecast_avg=f"${forecast_data.get('avg', 0):,.0f}"
    )

if __name__ == "__main__":
    app.run(debug=True)
