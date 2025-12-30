# Trader Performance vs Market Sentiment Analysis

## Assignment Overview

This project analyzes the relationship between Hyperliquid trader performance and Bitcoin market sentiment (Fear/Greed Index) to uncover patterns and provide insights for smarter trading strategies.

## Datasets

1. **Historical Trader Data** (Hyperliquid)
   - 211,224 rows of trading data
   - Columns: Account, Coin, Execution Price, Size Tokens, Size USD, Side, Timestamp, Start Position, Direction, Closed PnL, Fees, etc.
   - Date range: 2023-05-01 to 2025-05-01
   - 32 unique accounts, 246 unique coins

2. **Fear/Greed Index Data** (Bitcoin Market Sentiment)
   - 2,644 rows of daily sentiment data
   - Columns: timestamp, value, classification, date
   - Date range: 2018-02-01 to 2025-05-02
   - Sentiment classifications: Extreme Fear, Fear, Neutral, Greed, Extreme Greed

## Key Findings

### Market Sentiment Patterns
- Fear/Greed Index ranges from 5.0 to 95.0
- Most common sentiment: **Fear** (781 days)
- Average Fear/Greed Value: 46.98 (slightly bearish)

### Trader Performance Insights
- **90.6%** of accounts are profitable
- Top performer's total PnL: **$2,143,382.60**
- Worst performer's total PnL: **-$167,621.12**
- Average PnL per account: **$321,779.97**
- Median PnL per account: **$117,655.08**

### Sentiment-Performance Relationship
- **Best performing sentiment**: Extreme Greed (Avg PnL: $67.89)
- **Worst performing sentiment**: Neutral (Avg PnL: $34.31)
- **Correlation** between sentiment value and average daily PnL: **0.037** (weak positive correlation)

### Trading Strategy Recommendations

1. **Sentiment-Based Strategy**:
   - Weak correlation detected: Sentiment alone may not be a strong predictor
   - Consider combining sentiment with other technical indicators
   - Optimal sentiment range for trading: **Extreme Greed** (Average PnL: $74.74)

2. **Risk Management**:
   - Average trade count per sentiment: 42,244 trades
   - Consider diversifying strategies across different sentiment regimes
   - Most profitable periods occur during Extreme Greed sentiment

3. **Key Insights**:
   - Traders perform better during extreme market conditions (Extreme Greed) than neutral conditions
   - The weak correlation suggests sentiment should be used as one factor among many
   - Top performers show consistent profitability across different sentiment regimes

## Project Structure

```
Assignment/
├── data/
│   ├── historical_trader_data.csv
│   └── fear_greed_index.csv
├── output/
│   ├── 1_sentiment_over_time.html
│   ├── 2_pnl_distribution.html
│   ├── 3_performance_by_sentiment.html
│   ├── 4_daily_performance.html
│   ├── 5_correlation_heatmap.html
│   ├── 6_top_performers_sentiment.html
│   ├── account_performance_summary.csv
│   ├── performance_by_sentiment.csv
│   ├── performance_by_range.csv
│   └── daily_metrics.csv
├── analysis_final.py
├── download_datasets.py
├── requirements.txt
└── README.md
```

## Installation & Usage

### Prerequisites
- Python 3.14+
- Required packages (see requirements.txt)

### Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Download datasets (if not already downloaded):
```bash
python download_datasets.py
```

3. Run the analysis:
```bash
python analysis_final.py
```

### Output Files

The analysis generates:

**Visualizations (HTML)**:
1. `1_sentiment_over_time.html` - Fear/Greed Index timeline with sentiment zones
2. `2_pnl_distribution.html` - Distribution of total PnL by account
3. `3_performance_by_sentiment.html` - Performance metrics by sentiment classification
4. `4_daily_performance.html` - Daily performance trends over time
5. `5_correlation_heatmap.html` - Correlation matrix visualization
6. `6_top_performers_sentiment.html` - Top 20 performers' sentiment patterns

**Data Exports (CSV)**:
- `account_performance_summary.csv` - Performance metrics per account
- `performance_by_sentiment.csv` - Aggregated performance by sentiment
- `performance_by_range.csv` - Performance by sentiment value ranges
- `daily_metrics.csv` - Daily aggregated metrics

## Analysis Methodology

1. **Data Preprocessing**:
   - Parsed timestamps and converted to date format
   - Converted numeric columns to appropriate types
   - Merged trader data with sentiment data on date

2. **Exploratory Data Analysis**:
   - Calculated account-level performance metrics
   - Analyzed sentiment distribution
   - Examined relationship between sentiment and performance

3. **Statistical Analysis**:
   - Correlation analysis between sentiment and performance metrics
   - Performance aggregation by sentiment classification
   - Performance analysis by sentiment value ranges

4. **Visualization**:
   - Interactive HTML visualizations using Plotly
   - Time series analysis
   - Distribution plots
   - Correlation heatmaps

## Technical Notes

- The analysis uses **Polars** for data processing (faster than pandas for large datasets)
- **Plotly** is used for interactive visualizations
- All visualizations are saved as HTML files for easy viewing in any web browser
- CSV exports are provided for further analysis

## Limitations & Future Work

1. **Correlation is Weak**: The weak correlation (0.037) suggests sentiment alone is not a strong predictor. Future analysis should:
   - Include additional factors (volatility, volume, technical indicators)
   - Use machine learning models for prediction
   - Consider time-lagged effects

2. **Data Scope**: 
   - Analysis covers 32 accounts over ~2 years
   - Consider expanding to more accounts and longer time periods

3. **Advanced Analysis**:
   - Implement predictive models
   - Analyze leverage effects
   - Study coin-specific patterns
   - Time-of-day and day-of-week effects

## Contact & Questions

For questions about this analysis, please refer to the code comments in `analysis_final.py` or review the generated output files.

