"""
Comprehensive Analysis: Trader Performance vs Market Sentiment
Using Polars for data processing (alternative to pandas)
"""

import polars as pl
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
try:
    plt.style.use('seaborn-v0_8-darkgrid')
except:
    plt.style.use('default')
sns.set_palette("husl")

print("="*80)
print("TRADER PERFORMANCE vs MARKET SENTIMENT ANALYSIS")
print("="*80)
print("\nLoading datasets...")

# Load datasets using Polars
try:
    trader_df = pl.read_csv('data/historical_trader_data.csv')
    sentiment_df = pl.read_csv('data/fear_greed_index.csv')
    print("✓ Datasets loaded successfully!")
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

# Convert timestamp columns
if 'Timestamp IST' in trader_df.columns:
    trader_df = trader_df.with_columns(
        pl.col('Timestamp IST').str.strptime(pl.Datetime, format='%d-%m-%Y %H:%M', strict=False)
    )
if 'Timestamp' in trader_df.columns:
    trader_df = trader_df.with_columns(
        pl.col('Timestamp').cast(pl.Int64, strict=False).map_elements(
            lambda x: datetime.fromtimestamp(x/1000) if x else None, return_dtype=pl.Datetime
        )
    )

# Convert numeric columns
numeric_cols = ['Execution Price', 'Size Tokens', 'Size USD', 'Start Position', 'Closed PnL', 'Fee']
for col in numeric_cols:
    if col in trader_df.columns:
        trader_df = trader_df.with_columns(pl.col(col).cast(pl.Float64, strict=False))

# Create date column for merging
if 'Timestamp IST' in trader_df.columns:
    trader_df = trader_df.with_columns(
        pl.col('Timestamp IST').dt.date().alias('Date')
    )
elif 'Timestamp' in trader_df.columns:
    trader_df = trader_df.with_columns(
        pl.col('Timestamp').dt.date().alias('Date')
    )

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
print(account_performance.head(10))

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
print(sentiment_dist)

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
print(performance_by_sentiment)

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
print(performance_by_range)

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

# Convert to pandas for correlation (if possible) or calculate manually
try:
    import pandas as pd
    daily_pd = daily_metrics.select(['Daily_Total_PnL', 'Daily_Avg_PnL', 'Sentiment_Value']).to_pandas()
    correlation = daily_pd.corr()
    print("\nCorrelation Matrix:")
    print(correlation)
except:
    # Manual correlation calculation
    print("\nCalculating correlations...")
    daily_pd = daily_metrics.select(['Daily_Total_PnL', 'Daily_Avg_PnL', 'Sentiment_Value']).to_pandas()
    correlation = daily_pd.corr()
    print("\nCorrelation Matrix:")
    print(correlation)

print("\n" + "="*80)
print("VISUALIZATIONS")
print("="*80)

# Create output directory for visualizations
import os
os.makedirs('output', exist_ok=True)

# Convert to pandas for plotting (polars can be converted)
trader_pd = trader_df.to_pandas()
sentiment_pd = sentiment_df.to_pandas()
merged_pd = merged_df.to_pandas()
account_perf_pd = account_performance.to_pandas()
perf_sentiment_pd = performance_by_sentiment.to_pandas()
perf_range_pd = performance_by_range.to_pandas()

# 1. Sentiment Distribution Over Time
print("\n1. Creating sentiment distribution visualization...")
plt.figure(figsize=(14, 6))
sentiment_pd_sorted = sentiment_pd.sort_values('date')
plt.plot(sentiment_pd_sorted['date'], sentiment_pd_sorted['value'], linewidth=2, alpha=0.7)
plt.axhline(y=50, color='r', linestyle='--', alpha=0.5, label='Neutral (50)')
plt.fill_between(sentiment_pd_sorted['date'], 0, 25, alpha=0.2, color='red', label='Extreme Fear')
plt.fill_between(sentiment_pd_sorted['date'], 25, 45, alpha=0.2, color='orange', label='Fear')
plt.fill_between(sentiment_pd_sorted['date'], 45, 55, alpha=0.2, color='yellow', label='Neutral')
plt.fill_between(sentiment_pd_sorted['date'], 55, 75, alpha=0.2, color='lightgreen', label='Greed')
plt.fill_between(sentiment_pd_sorted['date'], 75, 100, alpha=0.2, color='green', label='Extreme Greed')
plt.xlabel('Date', fontsize=12)
plt.ylabel('Fear/Greed Index Value', fontsize=12)
plt.title('Bitcoin Fear/Greed Index Over Time', fontsize=14, fontweight='bold')
plt.legend(loc='best')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('output/1_sentiment_over_time.png', dpi=300, bbox_inches='tight')
plt.close()

# 2. Trader Performance Distribution
print("2. Creating trader performance distribution...")
plt.figure(figsize=(12, 6))
plt.hist(account_perf_pd['Total_PnL'], bins=50, edgecolor='black', alpha=0.7)
plt.xlabel('Total PnL (USD)', fontsize=12)
plt.ylabel('Number of Accounts', fontsize=12)
plt.title('Distribution of Total PnL by Account', fontsize=14, fontweight='bold')
plt.axvline(x=0, color='r', linestyle='--', linewidth=2, label='Break Even')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('output/2_pnl_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

# 3. Performance by Sentiment Classification
print("3. Creating performance by sentiment visualization...")
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Total PnL by sentiment
perf_sentiment_pd.set_index('classification')['Total_PnL'].plot(kind='bar', ax=axes[0, 0], color='steelblue')
axes[0, 0].set_title('Total PnL by Sentiment Classification', fontweight='bold')
axes[0, 0].set_xlabel('Sentiment')
axes[0, 0].set_ylabel('Total PnL (USD)')
axes[0, 0].tick_params(axis='x', rotation=45)
axes[0, 0].grid(True, alpha=0.3)

# Average PnL by sentiment
perf_sentiment_pd.set_index('classification')['Avg_PnL'].plot(kind='bar', ax=axes[0, 1], color='coral')
axes[0, 1].set_title('Average PnL by Sentiment Classification', fontweight='bold')
axes[0, 1].set_xlabel('Sentiment')
axes[0, 1].set_ylabel('Average PnL (USD)')
axes[0, 1].tick_params(axis='x', rotation=45)
axes[0, 1].grid(True, alpha=0.3)

# Trade count by sentiment
perf_sentiment_pd.set_index('classification')['Trade_Count'].plot(kind='bar', ax=axes[1, 0], color='lightgreen')
axes[1, 0].set_title('Trade Count by Sentiment Classification', fontweight='bold')
axes[1, 0].set_xlabel('Sentiment')
axes[1, 0].set_ylabel('Number of Trades')
axes[1, 0].tick_params(axis='x', rotation=45)
axes[1, 0].grid(True, alpha=0.3)

# Scatter: Sentiment Value vs Average PnL
daily_pd_clean = daily_pd.dropna()
axes[1, 1].scatter(daily_pd_clean['Sentiment_Value'], daily_pd_clean['Daily_Avg_PnL'], 
                   alpha=0.6, s=50)
axes[1, 1].set_title('Sentiment Value vs Average Daily PnL', fontweight='bold')
axes[1, 1].set_xlabel('Fear/Greed Index Value')
axes[1, 1].set_ylabel('Average Daily PnL (USD)')
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('output/3_performance_by_sentiment.png', dpi=300, bbox_inches='tight')
plt.close()

# 4. Daily Performance Over Time
print("4. Creating daily performance over time visualization...")
daily_metrics_pd = daily_metrics.to_pandas()
fig, axes = plt.subplots(2, 1, figsize=(16, 10), sharex=True)

# Daily Total PnL
axes[0].plot(daily_metrics_pd['Date'], daily_metrics_pd['Daily_Total_PnL'], 
             linewidth=2, alpha=0.7, color='steelblue')
axes[0].axhline(y=0, color='r', linestyle='--', alpha=0.5)
axes[0].set_ylabel('Daily Total PnL (USD)', fontsize=12)
axes[0].set_title('Daily Total PnL Over Time', fontsize=14, fontweight='bold')
axes[0].grid(True, alpha=0.3)

# Daily Trade Count
axes[1].plot(daily_metrics_pd['Date'], daily_metrics_pd['Daily_Trade_Count'], 
             linewidth=2, alpha=0.7, color='coral')
axes[1].set_xlabel('Date', fontsize=12)
axes[1].set_ylabel('Daily Trade Count', fontsize=12)
axes[1].set_title('Daily Trade Count Over Time', fontsize=14, fontweight='bold')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('output/4_daily_performance.png', dpi=300, bbox_inches='tight')
plt.close()

# 5. Sentiment vs Performance Heatmap
print("5. Creating correlation heatmap...")
plt.figure(figsize=(10, 8))
sns.heatmap(correlation, annot=True, fmt='.3f', cmap='coolwarm', center=0, 
            square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('Correlation Matrix: Performance vs Sentiment', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('output/5_correlation_heatmap.png', dpi=300, bbox_inches='tight')
plt.close()

# 6. Top Performers Analysis
print("6. Creating top performers analysis...")
top_accounts = account_perf_pd.head(20)['Account'].tolist()
top_traders_data = merged_pd[merged_pd['Account'].isin(top_accounts)]

top_performers_sentiment = top_traders_data.groupby('classification').agg({
    'Closed PnL': 'sum'
}).sort_values('Closed PnL', ascending=False)

plt.figure(figsize=(12, 6))
top_performers_sentiment['Closed PnL'].plot(kind='bar', color='gold')
plt.title('Top 20 Performers: PnL by Sentiment Classification', fontsize=14, fontweight='bold')
plt.xlabel('Sentiment Classification')
plt.ylabel('Total PnL (USD)')
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('output/6_top_performers_sentiment.png', dpi=300, bbox_inches='tight')
plt.close()

print("\n✓ All visualizations created successfully!")

print("\n" + "="*80)
print("KEY INSIGHTS AND RECOMMENDATIONS")
print("="*80)

# Generate insights
sentiment_dist_pd = sentiment_dist.to_pandas()
print("\n1. MARKET SENTIMENT PATTERNS:")
print(f"   - The Fear/Greed Index ranges from {sentiment_df['value'].min()} to {sentiment_df['value'].max()}")
most_common = sentiment_dist_pd.loc[sentiment_dist_pd['count'].idxmax(), 'classification']
most_common_count = sentiment_dist_pd['count'].max()
print(f"   - Most common sentiment: {most_common} ({most_common_count} days)")

print("\n2. TRADER PERFORMANCE INSIGHTS:")
profit_pct = (profitable / total_accounts * 100) if total_accounts > 0 else 0
print(f"   - {profit_pct:.1f}% of accounts are profitable")
print(f"   - Top performer's total PnL: ${account_performance['Total_PnL'].max():,.2f}")
print(f"   - Worst performer's total PnL: ${account_performance['Total_PnL'].min():,.2f}")

print("\n3. SENTIMENT-PERFORMANCE RELATIONSHIP:")
perf_sentiment_pd_sorted = perf_sentiment_pd.sort_values('Avg_PnL', ascending=False)
best_sentiment = perf_sentiment_pd_sorted.iloc[0]['classification']
best_avg_pnl = perf_sentiment_pd_sorted.iloc[0]['Avg_PnL']
worst_sentiment = perf_sentiment_pd_sorted.iloc[-1]['classification']
worst_avg_pnl = perf_sentiment_pd_sorted.iloc[-1]['Avg_PnL']

print(f"   - Best performing sentiment: {best_sentiment} (Avg PnL: ${best_avg_pnl:,.2f})")
print(f"   - Worst performing sentiment: {worst_sentiment} (Avg PnL: ${worst_avg_pnl:,.2f})")

corr_sentiment_pnl = correlation.loc['Sentiment_Value', 'Daily_Avg_PnL'] if 'Sentiment_Value' in correlation.index else 0
print(f"   - Correlation between sentiment value and average daily PnL: {corr_sentiment_pnl:.3f}")

print("\n4. TRADING STRATEGY RECOMMENDATIONS:")
if corr_sentiment_pnl > 0.1:
    print("   ✓ Positive correlation detected: Higher sentiment (greed) correlates with better performance")
    print("   → Consider increasing position sizes during Greed/Extreme Greed periods")
elif corr_sentiment_pnl < -0.1:
    print("   ✓ Negative correlation detected: Lower sentiment (fear) correlates with better performance")
    print("   → Consider contrarian strategies: Buy during Fear/Extreme Fear periods")
else:
    print("   → Weak correlation: Sentiment alone may not be a strong predictor")
    print("   → Consider combining sentiment with other technical indicators")

perf_range_pd_sorted = perf_range_pd.sort_values('Avg_PnL', ascending=False)
best_range = perf_range_pd_sorted.iloc[0]['Sentiment_Range']
best_range_pnl = perf_range_pd_sorted.iloc[0]['Avg_PnL']
print(f"\n   → Optimal sentiment range for trading: {best_range}")
print(f"     (Average PnL: ${best_range_pnl:,.2f})")

print("\n5. RISK MANAGEMENT:")
avg_trades = perf_sentiment_pd['Trade_Count'].mean()
print(f"   - Average trade count per sentiment: {avg_trades:.0f} trades")
print(f"   - Consider diversifying strategies across different sentiment regimes")

print("\n" + "="*80)
print("ANALYSIS COMPLETE!")
print("="*80)
print("\nAll visualizations saved to the 'output' directory.")
print("\nGenerated files:")
print("  1. 1_sentiment_over_time.png - Fear/Greed Index timeline")
print("  2. 2_pnl_distribution.png - Distribution of trader PnL")
print("  3. 3_performance_by_sentiment.png - Performance metrics by sentiment")
print("  4. 4_daily_performance.png - Daily performance trends")
print("  5. 5_correlation_heatmap.png - Correlation analysis")
print("  6. 6_top_performers_sentiment.png - Top performers' sentiment patterns")

