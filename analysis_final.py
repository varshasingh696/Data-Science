"""
Comprehensive Analysis: Trader Performance vs Market Sentiment
Using Polars for data processing and Plotly for visualizations
"""

import polars as pl
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("TRADER PERFORMANCE vs MARKET SENTIMENT ANALYSIS")
print("="*80)
print("\nLoading datasets...")

# Load datasets using Polars
try:
    trader_df = pl.read_csv('data/historical_trader_data.csv')
    sentiment_df = pl.read_csv('data/fear_greed_index.csv')
    print("[OK] Datasets loaded successfully!")
except Exception as e:
    print(f"Error loading datasets: {e}")
    exit(1)

print(f"\nHistorical Trader Data: {trader_df.shape[0]:,} rows, {trader_df.shape[1]} columns")
print(f"Fear/Greed Index Data: {sentiment_df.shape[0]:,} rows, {sentiment_df.shape[1]} columns")

# Display basic info
print("\n" + "="*80)
print("DATASET OVERVIEW")
print("="*80)

print("\nHistorical Trader Data Columns:")
print(trader_df.columns)

print("\nFear/Greed Index Columns:")
print(sentiment_df.columns)

print("\n" + "-"*80)
print("DATA PREPROCESSING")
print("-"*80)

# Preprocess trader data
print("\n1. Preprocessing Historical Trader Data...")

# Convert timestamp columns - handle different formats
if 'Timestamp IST' in trader_df.columns:
    trader_df = trader_df.with_columns(
        pl.col('Timestamp IST').str.strptime(pl.Datetime, format='%d-%m-%Y %H:%M', strict=False)
    )
    trader_df = trader_df.with_columns(
        pl.col('Timestamp IST').dt.date().alias('Date')
    )
elif 'Timestamp' in trader_df.columns:
    # Try to parse as milliseconds timestamp
    try:
        trader_df = trader_df.with_columns(
            pl.col('Timestamp').cast(pl.Int64, strict=False)
        )
        trader_df = trader_df.with_columns(
            (pl.col('Timestamp') / 1000).cast(pl.Int64).map_elements(
                lambda x: datetime.fromtimestamp(x).date() if x and x > 0 else None,
                return_dtype=pl.Date
            ).alias('Date')
        )
    except:
        # If that fails, try as datetime string
        trader_df = trader_df.with_columns(
            pl.col('Timestamp').str.strptime(pl.Datetime, strict=False).dt.date().alias('Date')
        )

# Convert numeric columns
numeric_cols = ['Execution Price', 'Size Tokens', 'Size USD', 'Start Position', 'Closed PnL', 'Fee']
for col in numeric_cols:
    if col in trader_df.columns:
        trader_df = trader_df.with_columns(pl.col(col).cast(pl.Float64, strict=False))

# Filter out rows with null dates
trader_df = trader_df.filter(pl.col('Date').is_not_null())

date_range = trader_df.select([
    pl.col('Date').min().alias('min_date'),
    pl.col('Date').max().alias('max_date')
])
print(f"   - Date range: {date_range['min_date'][0]} to {date_range['max_date'][0]}")
print(f"   - Unique accounts: {trader_df['Account'].n_unique():,}")
if 'Coin' in trader_df.columns:
    print(f"   - Unique coins: {trader_df['Coin'].n_unique()}")

# Preprocess sentiment data
print("\n2. Preprocessing Fear/Greed Index Data...")

sentiment_df = sentiment_df.with_columns(
    pl.col('date').str.strptime(pl.Datetime, format='%Y-%m-%d', strict=False),
    pl.col('value').cast(pl.Float64, strict=False)
)

sentiment_df = sentiment_df.with_columns(
    pl.col('date').dt.date().alias('Date')
)

sentiment_date_range = sentiment_df.select([
    pl.col('Date').min().alias('min_date'),
    pl.col('Date').max().alias('max_date')
])
print(f"   - Date range: {sentiment_date_range['min_date'][0]} to {sentiment_date_range['max_date'][0]}")
print(f"   - Sentiment classifications: {sentiment_df['classification'].unique().to_list()}")

# Merge datasets
print("\n3. Merging datasets...")
merged_df = trader_df.join(sentiment_df, on='Date', how='inner', suffix='_sentiment')
print(f"   - Merged dataset: {merged_df.shape[0]:,} rows")

print("\n" + "="*80)
print("EXPLORATORY DATA ANALYSIS")
print("="*80)

# 1. Trader Performance Metrics
print("\n1. TRADER PERFORMANCE METRICS")
print("-"*80)

# Calculate performance metrics per account
account_performance = trader_df.group_by('Account').agg([
    pl.col('Closed PnL').sum().alias('Total_PnL'),
    pl.col('Closed PnL').mean().alias('Avg_PnL'),
    pl.col('Closed PnL').count().alias('Trade_Count'),
    pl.col('Closed PnL').std().alias('PnL_Std'),
    pl.col('Size USD').sum().alias('Total_Volume_USD'),
    pl.col('Fee').sum().alias('Total_Fees')
]).sort('Total_PnL', descending=True)

print(f"\nTop 10 Accounts by Total PnL:")
try:
    account_perf_pd = account_performance.head(10).to_pandas()
    print(account_perf_pd.to_string())
except:
    print("(Data available - see CSV output for details)")

profitable = account_performance.filter(pl.col('Total_PnL') > 0).height
losing = account_performance.filter(pl.col('Total_PnL') < 0).height
total_accounts = account_performance.height

print(f"\nPerformance Statistics:")
print(f"   - Total profitable accounts: {profitable:,}")
print(f"   - Total losing accounts: {losing:,}")
print(f"   - Average PnL per account: ${account_performance['Total_PnL'].mean():,.2f}")
print(f"   - Median PnL per account: ${account_performance['Total_PnL'].median():,.2f}")

# 2. Market Sentiment Analysis
print("\n2. MARKET SENTIMENT ANALYSIS")
print("-"*80)

sentiment_dist = sentiment_df.group_by('classification').agg([
    pl.count().alias('count')
]).sort('count', descending=True)

print("\nSentiment Distribution:")
try:
    sentiment_dist_pd = sentiment_dist.to_pandas()
    print(sentiment_dist_pd.to_string())
except:
    print("(Data available - see analysis output)")

print(f"\nSentiment Statistics:")
print(f"   - Average Fear/Greed Value: {sentiment_df['value'].mean():.2f}")
print(f"   - Min Value: {sentiment_df['value'].min()}")
print(f"   - Max Value: {sentiment_df['value'].max()}")

# 3. Relationship Analysis
print("\n3. RELATIONSHIP BETWEEN TRADER PERFORMANCE AND SENTIMENT")
print("-"*80)

# Performance by sentiment
performance_by_sentiment = merged_df.group_by('classification').agg([
    pl.col('Closed PnL').sum().alias('Total_PnL'),
    pl.col('Closed PnL').mean().alias('Avg_PnL'),
    pl.col('Closed PnL').count().alias('Trade_Count'),
    pl.col('Closed PnL').std().alias('PnL_Std'),
    pl.col('value').mean().alias('Avg_Sentiment_Value')
]).sort('Avg_PnL', descending=True)

print("\nTrader Performance by Market Sentiment:")
try:
    perf_sentiment_pd = performance_by_sentiment.to_pandas()
    print(perf_sentiment_pd.to_string())
except:
    print("(Data available - see CSV output for details)")

# Performance by sentiment value ranges
merged_df = merged_df.with_columns(
    pl.when(pl.col('value') <= 25).then(pl.lit('Extreme Fear'))
    .when(pl.col('value') <= 45).then(pl.lit('Fear'))
    .when(pl.col('value') <= 55).then(pl.lit('Neutral'))
    .when(pl.col('value') <= 75).then(pl.lit('Greed'))
    .otherwise(pl.lit('Extreme Greed'))
    .alias('Sentiment_Range')
)

performance_by_range = merged_df.group_by('Sentiment_Range').agg([
    pl.col('Closed PnL').sum().alias('Total_PnL'),
    pl.col('Closed PnL').mean().alias('Avg_PnL'),
    pl.col('Closed PnL').count().alias('Trade_Count'),
    pl.col('value').mean().alias('Avg_Sentiment_Value')
]).sort('Avg_PnL', descending=True)

print("\nTrader Performance by Sentiment Value Range:")
try:
    perf_range_pd = performance_by_range.to_pandas()
    print(perf_range_pd.to_string())
except:
    print("(Data available - see CSV output for details)")

# Correlation analysis
print("\n4. CORRELATION ANALYSIS")
print("-"*80)

# Calculate daily aggregated metrics
daily_metrics = merged_df.group_by('Date').agg([
    pl.col('Closed PnL').sum().alias('Daily_Total_PnL'),
    pl.col('Closed PnL').mean().alias('Daily_Avg_PnL'),
    pl.col('Closed PnL').count().alias('Daily_Trade_Count'),
    pl.col('value').first().alias('Sentiment_Value'),
    pl.col('classification').first().alias('Sentiment_Class')
]).sort('Date')

# Calculate correlation using Polars
daily_corr = daily_metrics.select([
    pl.corr('Daily_Total_PnL', 'Sentiment_Value').alias('TotalPnL_vs_Sentiment'),
    pl.corr('Daily_Avg_PnL', 'Sentiment_Value').alias('AvgPnL_vs_Sentiment'),
    pl.corr('Daily_Total_PnL', 'Daily_Avg_PnL').alias('TotalPnL_vs_AvgPnL')
])

print("\nCorrelation Analysis:")
print(f"   - Total PnL vs Sentiment Value: {daily_corr['TotalPnL_vs_Sentiment'][0]:.3f}")
print(f"   - Average PnL vs Sentiment Value: {daily_corr['AvgPnL_vs_Sentiment'][0]:.3f}")
print(f"   - Total PnL vs Average PnL: {daily_corr['TotalPnL_vs_AvgPnL'][0]:.3f}")

# Create correlation matrix for visualization (manual construction)
corr_data = daily_metrics.select(['Daily_Total_PnL', 'Daily_Avg_PnL', 'Sentiment_Value'])
corr_matrix_data = {
    'Daily_Total_PnL': [
        1.0,
        corr_data.select(pl.corr('Daily_Total_PnL', 'Daily_Avg_PnL'))['Daily_Total_PnL'][0],
        corr_data.select(pl.corr('Daily_Total_PnL', 'Sentiment_Value'))['Daily_Total_PnL'][0]
    ],
    'Daily_Avg_PnL': [
        corr_data.select(pl.corr('Daily_Total_PnL', 'Daily_Avg_PnL'))['Daily_Total_PnL'][0],
        1.0,
        corr_data.select(pl.corr('Daily_Avg_PnL', 'Sentiment_Value'))['Daily_Avg_PnL'][0]
    ],
    'Sentiment_Value': [
        corr_data.select(pl.corr('Daily_Total_PnL', 'Sentiment_Value'))['Daily_Total_PnL'][0],
        corr_data.select(pl.corr('Daily_Avg_PnL', 'Sentiment_Value'))['Daily_Avg_PnL'][0],
        1.0
    ]
}
correlation = pl.DataFrame(corr_matrix_data, schema={
    'Daily_Total_PnL': pl.Float64,
    'Daily_Avg_PnL': pl.Float64,
    'Sentiment_Value': pl.Float64
})

print("\n" + "="*80)
print("CREATING VISUALIZATIONS")
print("="*80)

# Create output directory
import os
os.makedirs('output', exist_ok=True)

# Convert to pandas for easier plotting (using pyarrow which may fail, so handle gracefully)
try:
    sentiment_pd = sentiment_df.to_pandas()
    account_perf_pd = account_performance.to_pandas()
    perf_sentiment_pd = performance_by_sentiment.to_pandas()
    perf_range_pd = performance_by_range.to_pandas()
    daily_metrics_pd = daily_metrics.to_pandas()
except Exception as e:
    print(f"\nWarning: Could not convert to pandas for plotting: {e}")
    print("Creating visualizations using Polars data directly...")
    # Use polars data directly - convert to dict/list for plotly
    sentiment_pd = None
    account_perf_pd = None
    perf_sentiment_pd = None
    perf_range_pd = None
    daily_metrics_pd = None

# 1. Sentiment Distribution Over Time
print("\n1. Creating sentiment distribution visualization...")
fig = go.Figure()

if sentiment_pd is not None:
    sentiment_pd_sorted = sentiment_pd.sort_values('date')
    dates = sentiment_pd_sorted['date'].tolist()
    values = sentiment_pd_sorted['value'].tolist()
else:
    sentiment_sorted = sentiment_df.sort('date')
    dates = sentiment_sorted['date'].to_list()
    values = sentiment_sorted['value'].to_list()

# Add sentiment value line
fig.add_trace(go.Scatter(
    x=dates,
    y=values,
    mode='lines',
    name='Fear/Greed Index',
    line=dict(width=2, color='steelblue')
))

# Add sentiment zones
fig.add_hrect(y0=0, y1=25, fillcolor="red", opacity=0.2, layer="below", line_width=0, annotation_text="Extreme Fear")
fig.add_hrect(y0=25, y1=45, fillcolor="orange", opacity=0.2, layer="below", line_width=0, annotation_text="Fear")
fig.add_hrect(y0=45, y1=55, fillcolor="yellow", opacity=0.2, layer="below", line_width=0, annotation_text="Neutral")
fig.add_hrect(y0=55, y1=75, fillcolor="lightgreen", opacity=0.2, layer="below", line_width=0, annotation_text="Greed")
fig.add_hrect(y0=75, y1=100, fillcolor="green", opacity=0.2, layer="below", line_width=0, annotation_text="Extreme Greed")

fig.add_hline(y=50, line_dash="dash", line_color="red", annotation_text="Neutral (50)")

fig.update_layout(
    title='Bitcoin Fear/Greed Index Over Time',
    xaxis_title='Date',
    yaxis_title='Fear/Greed Index Value',
    hovermode='x unified',
    height=500,
    template='plotly_white'
)
fig.write_html('output/1_sentiment_over_time.html')
print("   [OK] Saved: output/1_sentiment_over_time.html")

# 2. Trader Performance Distribution
print("2. Creating trader performance distribution...")
fig = go.Figure()

if account_perf_pd is not None:
    pnl_values = account_perf_pd['Total_PnL'].tolist()
else:
    pnl_values = account_performance['Total_PnL'].to_list()

fig.add_trace(go.Histogram(
    x=pnl_values,
    nbinsx=50,
    marker_color='steelblue',
    opacity=0.7
))

fig.add_vline(x=0, line_dash="dash", line_color="red", annotation_text="Break Even")

fig.update_layout(
    title='Distribution of Total PnL by Account',
    xaxis_title='Total PnL (USD)',
    yaxis_title='Number of Accounts',
    height=500,
    template='plotly_white'
)
fig.write_html('output/2_pnl_distribution.html')
print("   [OK] Saved: output/2_pnl_distribution.html")

# 3. Performance by Sentiment Classification
print("3. Creating performance by sentiment visualization...")
fig = make_subplots(
    rows=2, cols=2,
    subplot_titles=('Total PnL by Sentiment', 'Average PnL by Sentiment', 
                    'Trade Count by Sentiment', 'Sentiment Value vs Avg Daily PnL'),
    specs=[[{"type": "bar"}, {"type": "bar"}],
           [{"type": "bar"}, {"type": "scatter"}]]
)

if perf_sentiment_pd is not None:
    classifications = perf_sentiment_pd['classification'].tolist()
    total_pnl = perf_sentiment_pd['Total_PnL'].tolist()
    avg_pnl = perf_sentiment_pd['Avg_PnL'].tolist()
    trade_count = perf_sentiment_pd['Trade_Count'].tolist()
else:
    classifications = performance_by_sentiment['classification'].to_list()
    total_pnl = performance_by_sentiment['Total_PnL'].to_list()
    avg_pnl = performance_by_sentiment['Avg_PnL'].to_list()
    trade_count = performance_by_sentiment['Trade_Count'].to_list()

# Total PnL
fig.add_trace(
    go.Bar(x=classifications, y=total_pnl, 
           name='Total PnL', marker_color='steelblue'),
    row=1, col=1
)

# Average PnL
fig.add_trace(
    go.Bar(x=classifications, y=avg_pnl, 
           name='Avg PnL', marker_color='coral'),
    row=1, col=2
)

# Trade Count
fig.add_trace(
    go.Bar(x=classifications, y=trade_count, 
           name='Trade Count', marker_color='lightgreen'),
    row=2, col=1
)

# Scatter plot
if daily_metrics_pd is not None:
    daily_clean = daily_metrics_pd[['Sentiment_Value', 'Daily_Avg_PnL']].dropna()
    sentiment_vals = daily_clean['Sentiment_Value'].tolist()
    avg_pnl_vals = daily_clean['Daily_Avg_PnL'].tolist()
else:
    daily_clean = daily_metrics.select(['Sentiment_Value', 'Daily_Avg_PnL']).drop_nulls()
    sentiment_vals = daily_clean['Sentiment_Value'].to_list()
    avg_pnl_vals = daily_clean['Daily_Avg_PnL'].to_list()

fig.add_trace(
    go.Scatter(x=sentiment_vals, y=avg_pnl_vals,
               mode='markers', name='Daily Performance', marker=dict(size=8, opacity=0.6)),
    row=2, col=2
)

fig.update_xaxes(title_text="Sentiment", row=1, col=1)
fig.update_xaxes(title_text="Sentiment", row=1, col=2)
fig.update_xaxes(title_text="Sentiment", row=2, col=1)
fig.update_xaxes(title_text="Fear/Greed Index Value", row=2, col=2)

fig.update_yaxes(title_text="Total PnL (USD)", row=1, col=1)
fig.update_yaxes(title_text="Average PnL (USD)", row=1, col=2)
fig.update_yaxes(title_text="Number of Trades", row=2, col=1)
fig.update_yaxes(title_text="Average Daily PnL (USD)", row=2, col=2)

fig.update_layout(
    title_text='Performance Metrics by Sentiment Classification',
    height=1000,
    template='plotly_white',
    showlegend=False
)
fig.write_html('output/3_performance_by_sentiment.html')
print("   [OK] Saved: output/3_performance_by_sentiment.html")

# 4. Daily Performance Over Time
print("4. Creating daily performance over time visualization...")
fig = make_subplots(
    rows=2, cols=1,
    subplot_titles=('Daily Total PnL Over Time', 'Daily Trade Count Over Time'),
    vertical_spacing=0.1
)

if daily_metrics_pd is not None:
    dates = daily_metrics_pd['Date'].tolist()
    total_pnl_daily = daily_metrics_pd['Daily_Total_PnL'].tolist()
    trade_count_daily = daily_metrics_pd['Daily_Trade_Count'].tolist()
else:
    dates = daily_metrics['Date'].to_list()
    total_pnl_daily = daily_metrics['Daily_Total_PnL'].to_list()
    trade_count_daily = daily_metrics['Daily_Trade_Count'].to_list()

fig.add_trace(
    go.Scatter(x=dates, y=total_pnl_daily,
               mode='lines', name='Daily Total PnL', line=dict(width=2, color='steelblue')),
    row=1, col=1
)

fig.add_hline(y=0, line_dash="dash", line_color="red", row=1, col=1)

fig.add_trace(
    go.Scatter(x=dates, y=trade_count_daily,
               mode='lines', name='Daily Trade Count', line=dict(width=2, color='coral')),
    row=2, col=1
)

fig.update_xaxes(title_text="Date", row=2, col=1)
fig.update_yaxes(title_text="Daily Total PnL (USD)", row=1, col=1)
fig.update_yaxes(title_text="Daily Trade Count", row=2, col=1)

fig.update_layout(
    title_text='Daily Performance Metrics Over Time',
    height=800,
    template='plotly_white',
    showlegend=False
)
fig.write_html('output/4_daily_performance.html')
print("   [OK] Saved: output/4_daily_performance.html")

# 5. Correlation Heatmap
print("5. Creating correlation heatmap...")
corr_values = [
    [correlation['Daily_Total_PnL'][0], correlation['Daily_Total_PnL'][1], correlation['Daily_Total_PnL'][2]],
    [correlation['Daily_Avg_PnL'][0], correlation['Daily_Avg_PnL'][1], correlation['Daily_Avg_PnL'][2]],
    [correlation['Sentiment_Value'][0], correlation['Sentiment_Value'][1], correlation['Sentiment_Value'][2]]
]
fig = go.Figure(data=go.Heatmap(
    z=corr_values,
    x=['Daily_Total_PnL', 'Daily_Avg_PnL', 'Sentiment_Value'],
    y=['Daily_Total_PnL', 'Daily_Avg_PnL', 'Sentiment_Value'],
    colorscale='RdBu',
    zmid=0,
    text=corr_values,
    texttemplate='%{text:.3f}',
    textfont={"size": 12},
    colorbar=dict(title="Correlation")
))

fig.update_layout(
    title='Correlation Matrix: Performance vs Sentiment',
    height=600,
    template='plotly_white'
)
fig.write_html('output/5_correlation_heatmap.html')
print("   [OK] Saved: output/5_correlation_heatmap.html")

# 6. Top Performers Analysis
print("6. Creating top performers analysis...")
top_accounts = account_performance.head(20)['Account'].to_list()
top_traders_data = merged_df.filter(pl.col('Account').is_in(top_accounts))

top_performers_sentiment = top_traders_data.group_by('classification').agg([
    pl.col('Closed PnL').sum().alias('Total_PnL')
]).sort('Total_PnL', descending=True)

fig = go.Figure()

fig.add_trace(go.Bar(
    x=top_performers_sentiment['classification'].to_list(),
    y=top_performers_sentiment['Total_PnL'].to_list(),
    marker_color='gold'
))

fig.update_layout(
    title='Top 20 Performers: PnL by Sentiment Classification',
    xaxis_title='Sentiment Classification',
    yaxis_title='Total PnL (USD)',
    height=500,
    template='plotly_white'
)
fig.write_html('output/6_top_performers_sentiment.html')
print("   [OK] Saved: output/6_top_performers_sentiment.html")

print("\n[OK] All visualizations created successfully!")

print("\n" + "="*80)
print("KEY INSIGHTS AND RECOMMENDATIONS")
print("="*80)

# Generate insights
print("\n1. MARKET SENTIMENT PATTERNS:")
print(f"   - The Fear/Greed Index ranges from {sentiment_df['value'].min()} to {sentiment_df['value'].max()}")
most_common_row = sentiment_dist.sort('count', descending=True).head(1)
most_common = most_common_row['classification'][0]
most_common_count = most_common_row['count'][0]
print(f"   - Most common sentiment: {most_common} ({most_common_count} days)")

print("\n2. TRADER PERFORMANCE INSIGHTS:")
profit_pct = (profitable / total_accounts * 100) if total_accounts > 0 else 0
print(f"   - {profit_pct:.1f}% of accounts are profitable")
print(f"   - Top performer's total PnL: ${account_performance['Total_PnL'].max():,.2f}")
print(f"   - Worst performer's total PnL: ${account_performance['Total_PnL'].min():,.2f}")

print("\n3. SENTIMENT-PERFORMANCE RELATIONSHIP:")
perf_sentiment_sorted = performance_by_sentiment.sort('Avg_PnL', descending=True)
best_sentiment = perf_sentiment_sorted.head(1)['classification'][0]
best_avg_pnl = perf_sentiment_sorted.head(1)['Avg_PnL'][0]
worst_sentiment = perf_sentiment_sorted.tail(1)['classification'][0]
worst_avg_pnl = perf_sentiment_sorted.tail(1)['Avg_PnL'][0]

print(f"   - Best performing sentiment: {best_sentiment} (Avg PnL: ${best_avg_pnl:,.2f})")
print(f"   - Worst performing sentiment: {worst_sentiment} (Avg PnL: ${worst_avg_pnl:,.2f})")

corr_sentiment_pnl = daily_corr['AvgPnL_vs_Sentiment'][0]
print(f"   - Correlation between sentiment value and average daily PnL: {corr_sentiment_pnl:.3f}")

print("\n4. TRADING STRATEGY RECOMMENDATIONS:")
if corr_sentiment_pnl > 0.1:
    print("   [OK] Positive correlation detected: Higher sentiment (greed) correlates with better performance")
    print("   -> Consider increasing position sizes during Greed/Extreme Greed periods")
elif corr_sentiment_pnl < -0.1:
    print("   [OK] Negative correlation detected: Lower sentiment (fear) correlates with better performance")
    print("   -> Consider contrarian strategies: Buy during Fear/Extreme Fear periods")
else:
    print("   -> Weak correlation: Sentiment alone may not be a strong predictor")
    print("   -> Consider combining sentiment with other technical indicators")

perf_range_sorted = performance_by_range.sort('Avg_PnL', descending=True)
best_range = perf_range_sorted.head(1)['Sentiment_Range'][0]
best_range_pnl = perf_range_sorted.head(1)['Avg_PnL'][0]
print(f"\n   -> Optimal sentiment range for trading: {best_range}")
print(f"     (Average PnL: ${best_range_pnl:,.2f})")

print("\n5. RISK MANAGEMENT:")
avg_trades = performance_by_sentiment['Trade_Count'].mean()
print(f"   - Average trade count per sentiment: {avg_trades:.0f} trades")
print(f"   - Consider diversifying strategies across different sentiment regimes")

# Save summary statistics to CSV
print("\n6. Saving summary statistics...")
account_performance.write_csv('output/account_performance_summary.csv')
performance_by_sentiment.write_csv('output/performance_by_sentiment.csv')
performance_by_range.write_csv('output/performance_by_range.csv')
daily_metrics.write_csv('output/daily_metrics.csv')
print("   [OK] Summary statistics saved to CSV files")

print("\n" + "="*80)
print("ANALYSIS COMPLETE!")
print("="*80)
print("\nAll visualizations saved to the 'output' directory.")
print("\nGenerated files:")
print("  1. 1_sentiment_over_time.html - Fear/Greed Index timeline")
print("  2. 2_pnl_distribution.html - Distribution of trader PnL")
print("  3. 3_performance_by_sentiment.html - Performance metrics by sentiment")
print("  4. 4_daily_performance.html - Daily performance trends")
print("  5. 5_correlation_heatmap.html - Correlation analysis")
print("  6. 6_top_performers_sentiment.html - Top performers' sentiment patterns")
print("\nSummary CSV files:")
print("  - account_performance_summary.csv")
print("  - performance_by_sentiment.csv")
print("  - performance_by_range.csv")
print("  - daily_metrics.csv")

