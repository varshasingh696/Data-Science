"""
Script to download datasets from Google Drive
"""
import gdown
import os

# Create data directory if it doesn't exist
os.makedirs('data', exist_ok=True)

# Google Drive file IDs
historical_data_id = '1IAfLZwu6rJzyWKgBToqwSmmVYU6VbjVs'
fear_greed_data_id = '1PgQC0tO8XN-wqkNyghWc_-mnrYv_nhSf'

# Download URLs
historical_data_url = f'https://drive.google.com/uc?id={historical_data_id}'
fear_greed_data_url = f'https://drive.google.com/uc?id={fear_greed_data_id}'

# Download files
print("Downloading Historical Trader Data...")
gdown.download(historical_data_url, 'data/historical_trader_data.csv', quiet=False)

print("\nDownloading Fear/Greed Index Data...")
gdown.download(fear_greed_data_url, 'data/fear_greed_index.csv', quiet=False)

print("\nDownload complete!")

