# 📈 S&P 500 Crisis Analysis

## Overview

This project analyzes how major crises (COVID-19 crash, geopolitical shocks) impacted S&P 500 stocks from January 2020 to April 2022. The analysis includes volatility calculations, sector performance comparisons, correlation analysis, and K-Means clustering to identify distinct stock behavior patterns during market stress.

## Key Features

- **Data Cleaning & Preprocessing**: Handle missing values, remove weekends/holidays
- **Volatility Analysis**: Calculate 20-day rolling volatility across 500 stocks
- **Correlation Heatmaps**: Visualize stock correlation changes during crises
- **Sector Analysis**: Compare performance across GICS sectors
- **Event Studies**: Analyze market reactions to specific events
- **K-Means Clustering**: Group stocks based on crisis-time returns and volatility
- **Visualizations**: Generate publication-quality charts and diagrams

## Dataset

The analysis uses two main datasets:

- **SP_data_from_2020-01-01_to_2022-04-04.csv** – Daily closing prices for ~500 S&P 500 constituents
- **sector_map.csv** – GICS sector classification for each stock ticker

## Project Structure

```
sp500-crisis-analysis/
├── README.md                          ← You are here
├── requirements.txt                   ← Python dependencies
├── .gitignore                         ← Git ignore rules
│
├── data/                              ← Input datasets
│   ├── SP_data_from_2020-01-01_to-2022-04-04.csv
│   └── sector_map.csv
│
├── notebooks/                         ← Interactive analysis
│   └── analysis.ipynb                 ← Run in Jupyter
│
├── src/                               ← Python scripts
│   └── analysis.py                    ← Command-line version
│
└── outputs/                           ← Generated outputs
    └── charts/                        ← Saved visualizations
        ├── cluster_scatter.png
        ├── volatility_timeseries.png
        ├── correlation_heatmap.png
        └── sector_performance.png
```

## Setup Instructions

### Prerequisites

- Python 3.8 or higher
- pip (Python package installer)

### Step 1: Clone the Repository

```bash
git clone https://github.com/dhruvasharma09/sp500-crisis-analysis.git
cd sp500-crisis-analysis
```

### Step 2: Create a Virtual Environment

**On macOS/Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**On Windows (Command Prompt):**
```bash
python -m venv .venv
.venv\Scripts\activate
```

**On Windows (PowerShell):**
```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Run the Analysis

#### Option A: Interactive Jupyter Notebook

```bash
jupyter notebook notebooks/analysis.ipynb
```

Then:
1. A browser window will open
2. Click through the cells using "Run" button or Shift+Enter
3. See results and visualizations inline

#### Option B: Command-Line Python Script

```bash
python src/analysis.py
```

This runs all analysis in sequence and saves charts to `outputs/charts/`

## Analysis Workflow

1. **Data Loading**: Import price and sector data
2. **Data Cleaning**: Remove weekends, fill missing values, drop insufficient data
3. **Return Calculation**: Compute daily percentage changes
4. **Volatility**: Calculate 20-day rolling standard deviation
5. **Merging**: Combine returns with sector classifications
6. **Features**: Extract mean return and volatility per stock
7. **Clustering**: Apply K-Means (k=4) on normalized features
8. **Visualization**: Generate scatter plots, heatmaps, time series charts
9. **Export**: Save results and charts to `outputs/`

## Key Findings

- **Volatility Spikes**: Dramatic increases during early COVID-19 crash (March 2020)
- **Sector Variation**: Energy and Consumer Discretionary sectors showed largest shocks
- **Correlation Rise**: Overall market correlations increased during crises, reducing diversification benefits
- **Stock Clusters**: K-Means identified 4 distinct groups:
  - High-volatility, high-return stocks
  - Defensive stocks (low volatility, moderate returns)
  - Negative-return stocks (crisis losers)
  - Stable, moderate performers

## Usage Examples

### Run full analysis
```bash
python src/analysis.py
```

### Import in your own script
```python
import pandas as pd
from src.analysis import load_data, compute_returns, kmeans_clustering

df_prices = load_data('data/SP_data_from_2020-01-01_to-2022-04-04.csv')
returns = compute_returns(df_prices)
clusters = kmeans_clustering(returns, k=4)
```

### Load results from outputs
```python
import pandas as pd

# Load clustered stocks
clusters_df = pd.read_csv('outputs/stock_clusters.csv')
print(clusters_df.head())
```

## Dependencies

All required packages and versions are in `requirements.txt`:

- **pandas** (≥1.2): Data manipulation and analysis
- **numpy** (≥1.20): Numerical computing
- **matplotlib** (≥3.3): Plotting and visualization
- **seaborn** (≥0.11): Statistical data visualization
- **scikit-learn** (≥0.24): Machine learning (K-Means)
- **jupyter** (≥1.0): Interactive notebooks

## Visualization Examples

### Cluster Scatter Plot
Stock clusters based on average daily return vs. volatility:
- Different colors for each cluster
- Size of points may indicate trading volume
- Helps identify stock behavior categories

### Correlation Heatmap
Shows how stock correlations changed over time:
- Pre-crisis baseline (low correlations)
- Crisis period (correlations spike)
- Recovery phase (normalization)

### Volatility Time Series
20-day rolling volatility for major stocks:
- Spikes during March 2020 (COVID-19)
- Secondary spike around October 2021 (Evergrande)
- Baseline volatility visible in stable periods

### Sector Performance
Cumulative returns by sector:
- Relative outperformers (Tech, Healthcare)
- Underperformers (Energy, Financials)
- Sector-specific crisis impacts

## Customization

### Change Number of Clusters
Edit `src/analysis.py`:
```python
k = 4  # Change this to 3, 5, 6, etc.
clusters = KMeans(n_clusters=k, random_state=0).fit_predict(X)
```

### Change Rolling Window Size
```python
rolling_vol = returns.rolling(window=20).std()  # Change 20 to other value
```

### Filter by Date Range
```python
start_date = '2020-03-01'
end_date = '2020-05-01'
returns = returns.loc[start_date:end_date]
```

### Focus on Specific Sectors
```python
tech_stocks = returns_sectors[returns_sectors['Sector'] == 'Information Technology']
```

## Performance Notes

- **Data Size**: ~500 stocks × ~650 trading days = ~325,000 data points
- **Processing Time**: Analysis typically runs in 5-30 seconds on modern laptops
- **Memory Usage**: ~100-200 MB RAM
- **Output Size**: Charts are ~1-2 MB each

## Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'pandas'"
**Solution**: Virtual environment not activated or dependencies not installed
```bash
# Activate virtual environment
source .venv/bin/activate  # macOS/Linux
# OR
.venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### Issue: "No such file or directory: 'data/SP_data_from_2020-01-01_to-2022-04-04.csv'"
**Solution**: Data file missing or path incorrect
- Ensure CSV files are in the `data/` folder
- Check file names match exactly (case-sensitive on macOS/Linux)

### Issue: Charts not displaying in Jupyter
**Solution**: Ensure matplotlib backend is set correctly
```python
import matplotlib.pyplot as plt
%matplotlib inline
```

### Issue: "Permission denied" when running script
**Solution**: Make script executable (macOS/Linux)
```bash
chmod +x src/analysis.py
```

## References

### Official Documentation
- [pandas documentation](https://pandas.pydata.org/docs/)
- [scikit-learn documentation](https://scikit-learn.org/stable/)
- [matplotlib documentation](https://matplotlib.org/)
- [Python venv guide](https://docs.python.org/3/library/venv.html)

### Relevant Concepts
- [K-Means Clustering](https://scikit-learn.org/stable/modules/clustering.html#k-means)
- [Time Series Analysis](https://pandas.pydata.org/docs/user_guide/timeseries.html)
- [GICS Sector Classification](https://www.msci.com/our-solutions/indexes/gics)
- [Volatility Analysis](https://en.wikipedia.org/wiki/Volatility_(finance))

## Contributing

Want to improve this analysis? 

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/new-analysis`
3. Make your changes
4. Commit: `git commit -m "Add new analysis feature"`
5. Push: `git push origin feature/new-analysis`
6. Open a Pull Request

## Author

**Dhruva Sharma**
- GitHub: [@dhruvasharma09](https://github.com/dhruvasharma09)
- Portfolio: [Your Portfolio Link]
- Email: [Your Email]

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- **Data Source**: S&P 500 historical price data (2020-2022)
- **Course**: Usable AI - Carnegie Mellon University
- **Inspiration**: Understanding market behavior during crises
- **Tools**: Python data science stack (pandas, scikit-learn, matplotlib)

## Changelog

### Version 1.0.0 (2024)
- Initial release
- Data loading and cleaning
- Returns and volatility calculations
- K-Means clustering implementation
- Visualization suite (scatter plots, heatmaps, time series)
- Complete documentation

---

**Last Updated**: 2024
**Status**: Active & Maintained ✅

Questions? Open an issue on GitHub or contact the author.
