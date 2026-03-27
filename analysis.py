"""
S&P 500 Crisis Analysis - Python Script
========================================

This script analyzes how major crises (COVID-19, geopolitical shocks) impacted S&P 500 stocks.

Run this script with:
    python src/analysis.py

Output:
    - Charts saved to outputs/charts/
    - Analysis results printed to console
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Configure matplotlib and seaborn
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("=" * 80)
print("S&P 500 CRISIS ANALYSIS - Data Loading & Processing")
print("=" * 80)

# ============================================================================
# STEP 1: DATA LOADING
# ============================================================================
print("\n[1/6] Loading data files...")

try:
    df_prices = pd.read_csv('data/SP_data_from_2020-01-01_to-2022-04-04.csv', 
                            parse_dates=['Date'])
    print(f"✓ Loaded price data: {df_prices.shape[0]} rows × {df_prices.shape[1]} columns")
except FileNotFoundError:
    print("✗ Error: Could not find SP_data_from_2020-01-01_to-2022-04-04.csv in data/ folder")
    exit(1)

try:
    sector_map = pd.read_csv('data/sector_map.csv')
    print(f"✓ Loaded sector map: {sector_map.shape[0]} tickers")
except FileNotFoundError:
    print("✗ Error: Could not find sector_map.csv in data/ folder")
    exit(1)

# ============================================================================
# STEP 2: DATA CLEANING
# ============================================================================
print("\n[2/6] Cleaning data...")

# Set Date as index
df_prices.set_index('Date', inplace=True)

# Remove weekends and non-trading days
df_prices = df_prices.sort_index()
df_prices = df_prices[df_prices.index.dayofweek < 5]  # Keep only weekdays (Mon-Fri)
print(f"✓ Removed weekends: {df_prices.shape[0]} trading days remaining")

# Fill missing values
initial_nulls = df_prices.isnull().sum().sum()
df_prices = df_prices.fillna(method='ffill').fillna(method='bfill')
final_nulls = df_prices.isnull().sum().sum()
print(f"✓ Handled missing values: {initial_nulls} → {final_nulls}")

# Remove tickers with too much missing data
null_pct = df_prices.isnull().sum() / len(df_prices)
tickers_before = df_prices.shape[1]
df_prices = df_prices.loc[:, null_pct < 0.1]  # Keep tickers with <10% missing
print(f"✓ Removed sparse tickers: {tickers_before} → {df_prices.shape[1]} tickers")

print(f"✓ Final dataset: {df_prices.shape[0]} trading days × {df_prices.shape[1]} stocks")

# ============================================================================
# STEP 3: COMPUTE RETURNS AND VOLATILITY
# ============================================================================
print("\n[3/6] Computing returns and volatility...")

# Daily returns (percentage change)
returns = df_prices.pct_change().dropna()
print(f"✓ Computed daily returns: {returns.shape[0]} × {returns.shape[1]}")

# 20-day rolling volatility (standard deviation)
rolling_vol = returns.rolling(window=20).std()
print(f"✓ Computed 20-day rolling volatility")

# Summary statistics
mean_volatility = rolling_vol.mean().mean()
max_volatility = rolling_vol.max().max()
print(f"  - Mean volatility: {mean_volatility:.4f}")
print(f"  - Max volatility: {max_volatility:.4f}")

# ============================================================================
# STEP 4: MERGE WITH SECTOR INFORMATION
# ============================================================================
print("\n[4/6] Merging with sector data...")

# Prepare sector data
sector_map.rename(columns={'Ticker': 'Name'}, inplace=True)

# Convert returns to long format for merging
returns_long = returns.reset_index().melt(
    id_vars='Date', 
    var_name='Name', 
    value_name='PctChange'
)

# Merge with sectors
returns_sectors = pd.merge(returns_long, sector_map, how='left', on='Name')
print(f"✓ Merged returns with sectors: {returns_sectors.shape[0]} records")

# Count by sector
sector_counts = returns_sectors['Sector'].value_counts()
print(f"✓ Sectors represented:")
for sector, count in sector_counts.head().items():
    print(f"  - {sector}: {count} records")

# ============================================================================
# STEP 5: K-MEANS CLUSTERING
# ============================================================================
print("\n[5/6] Performing K-Means clustering...")

# Compute aggregate statistics per stock
avg_ret = returns.mean()
avg_vol = returns.abs().mean()

feat_df = pd.DataFrame({
    'Ticker': returns.columns,
    'avg_ret': avg_ret.values,
    'avg_vol': avg_vol.values
})

print(f"✓ Computed features for {len(feat_df)} stocks")
print(f"  - Average return: {avg_ret.mean():.4f}")
print(f"  - Average volatility: {avg_vol.mean():.4f}")

# Normalize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(feat_df[['avg_ret', 'avg_vol']])
print(f"✓ Normalized features")

# K-Means clustering
n_clusters = 4
kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
feat_df['cluster'] = kmeans.fit_predict(X_scaled)
print(f"✓ K-Means clustering complete (k={n_clusters})")

# Cluster statistics
for cluster in range(n_clusters):
    cluster_stocks = feat_df[feat_df['cluster'] == cluster]
    print(f"  - Cluster {cluster}: {len(cluster_stocks)} stocks")
    print(f"    Mean return: {cluster_stocks['avg_ret'].mean():.4f}")
    print(f"    Mean volatility: {cluster_stocks['avg_vol'].mean():.4f}")

# ============================================================================
# STEP 6: VISUALIZATIONS
# ============================================================================
print("\n[6/6] Generating visualizations...")

# Create outputs directory if it doesn't exist
import os
os.makedirs('outputs/charts', exist_ok=True)

# --- Chart 1: K-Means Cluster Scatter Plot ---
fig, ax = plt.subplots(figsize=(10, 6))
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A']
for cluster in range(n_clusters):
    cluster_data = feat_df[feat_df['cluster'] == cluster]
    ax.scatter(cluster_data['avg_ret'], 
              cluster_data['avg_vol'],
              label=f'Cluster {cluster}',
              s=100,
              alpha=0.7,
              color=colors[cluster])

ax.scatter(scaler.inverse_transform(kmeans.cluster_centers_)[:, 0],
          scaler.inverse_transform(kmeans.cluster_centers_)[:, 1],
          c='black', marker='X', s=300, edgecolors='white', 
          linewidth=2, label='Centroids')

ax.set_xlabel('Average Daily Return', fontsize=12, fontweight='bold')
ax.set_ylabel('Average Daily Volatility', fontsize=12, fontweight='bold')
ax.set_title('S&P 500 Stock Clusters: Returns vs. Volatility (2020-2022)', 
            fontsize=14, fontweight='bold', pad=20)
ax.legend(loc='best', fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('outputs/charts/01_cluster_scatter.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 01_cluster_scatter.png")
plt.close()

# --- Chart 2: Volatility Time Series ---
fig, ax = plt.subplots(figsize=(14, 6))

# Plot volatility for top 10 stocks by average volatility
top_vol_tickers = rolling_vol.mean().nlargest(10).index
for ticker in top_vol_tickers:
    ax.plot(rolling_vol.index, rolling_vol[ticker], label=ticker, alpha=0.7, linewidth=1.5)

ax.axvline(pd.Timestamp('2020-03-01'), color='red', linestyle='--', 
          linewidth=2, label='COVID-19 Crash', alpha=0.7)
ax.axvline(pd.Timestamp('2021-10-01'), color='orange', linestyle='--', 
          linewidth=2, label='Evergrande Crisis', alpha=0.7)

ax.set_xlabel('Date', fontsize=12, fontweight='bold')
ax.set_ylabel('20-Day Rolling Volatility', fontsize=12, fontweight='bold')
ax.set_title('Volatility Spikes During Crisis Events', fontsize=14, fontweight='bold', pad=20)
ax.legend(loc='best', fontsize=9, ncol=3)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('outputs/charts/02_volatility_timeseries.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 02_volatility_timeseries.png")
plt.close()

# --- Chart 3: Correlation Heatmap (COVID-19 Period) ---
covid_start = '2020-02-01'
covid_end = '2020-04-30'
covid_returns = returns.loc[covid_start:covid_end]

# Select top tickers by volatility for better visualization
top_tickers = returns.std().nlargest(20).index
covid_corr = covid_returns[top_tickers].corr()

fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(covid_corr, annot=False, cmap='coolwarm', center=0,
           square=True, ax=ax, cbar_kws={'label': 'Correlation'})
ax.set_title('Stock Correlations During COVID-19 Crash (Feb-Apr 2020)', 
            fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('outputs/charts/03_correlation_heatmap_covid.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 03_correlation_heatmap_covid.png")
plt.close()

# --- Chart 4: Sector Performance (Cumulative Returns) ---
fig, ax = plt.subplots(figsize=(12, 6))

# Compute sector returns
for sector in returns_sectors['Sector'].unique():
    if pd.isna(sector):
        continue
    
    sector_tickers = returns_sectors[returns_sectors['Sector'] == sector]['Name'].unique()
    sector_returns = returns[sector_tickers].mean(axis=1)
    cumulative_returns = (1 + sector_returns).cumprod() - 1
    
    ax.plot(cumulative_returns.index, cumulative_returns * 100, 
           label=sector, linewidth=2, alpha=0.8)

ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8, alpha=0.3)
ax.axvline(pd.Timestamp('2020-03-01'), color='red', linestyle='--', 
          linewidth=1.5, label='COVID-19 Crash', alpha=0.5)

ax.set_xlabel('Date', fontsize=12, fontweight='bold')
ax.set_ylabel('Cumulative Return (%)', fontsize=12, fontweight='bold')
ax.set_title('Sector Performance Over Time (2020-2022)', fontsize=14, fontweight='bold', pad=20)
ax.legend(loc='best', fontsize=9)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('outputs/charts/04_sector_performance.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 04_sector_performance.png")
plt.close()

# --- Chart 5: Cluster Composition by Sector ---
feat_df_with_sector = feat_df.merge(sector_map, left_on='Ticker', right_on='Name', how='left')
cluster_sector = pd.crosstab(feat_df_with_sector['cluster'], 
                             feat_df_with_sector['Sector'])

fig, ax = plt.subplots(figsize=(12, 6))
cluster_sector.plot(kind='bar', stacked=True, ax=ax, colormap='tab20')
ax.set_xlabel('Cluster', fontsize=12, fontweight='bold')
ax.set_ylabel('Number of Stocks', fontsize=12, fontweight='bold')
ax.set_title('Cluster Composition by Sector', fontsize=14, fontweight='bold', pad=20)
ax.set_xticklabels([f'Cluster {i}' for i in range(n_clusters)], rotation=0)
ax.legend(title='Sector', bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
plt.tight_layout()
plt.savefig('outputs/charts/05_cluster_sector_composition.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 05_cluster_sector_composition.png")
plt.close()

# ============================================================================
# SUMMARY AND EXPORT
# ============================================================================
print("\n" + "=" * 80)
print("ANALYSIS COMPLETE!")
print("=" * 80)

# Save cluster results
feat_df.to_csv('outputs/stock_clusters.csv', index=False)
print("\n✓ Saved: stock_clusters.csv (cluster assignments for all stocks)")

# Print summary statistics
print("\n📊 KEY FINDINGS:")
print(f"  • Analyzed {df_prices.shape[1]} S&P 500 stocks")
print(f"  • Period: {df_prices.index[0].strftime('%Y-%m-%d')} to {df_prices.index[-1].strftime('%Y-%m-%d')}")
print(f"  • Trading days: {len(df_prices)}")
print(f"  • Average volatility: {mean_volatility:.4f}")
print(f"  • Peak volatility: {max_volatility:.4f} (likely COVID-19 March 2020)")
print(f"  • Stock clusters identified: {n_clusters}")
print(f"  • Total charts generated: 5")

print("\n📈 CHARTS GENERATED:")
print("  1. 01_cluster_scatter.png - K-Means cluster visualization")
print("  2. 02_volatility_timeseries.png - Volatility over time with crisis markers")
print("  3. 03_correlation_heatmap_covid.png - Correlations during COVID-19")
print("  4. 04_sector_performance.png - Sector-level returns")
print("  5. 05_cluster_sector_composition.png - Cluster breakdown by sector")

print("\n📁 Location: outputs/charts/")
print("📄 Data: outputs/stock_clusters.csv")

print("\n🎉 Analysis ready for viewing and interpretation!")
print("=" * 80 + "\n")
