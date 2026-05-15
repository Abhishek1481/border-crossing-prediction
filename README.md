# Border Crossing Prediction

A data science project forecasting truck and bus traffic volumes at US land border ports using machine learning and time series methods, built on the Bureau of Transportation Statistics (BTS) Border Crossing Entry Data.

## Project Overview

US land border crossings process millions of vehicles, pedestrians, and cargo shipments monthly. Accurate traffic forecasts help port authorities allocate staffing, optimize infrastructure investment, and respond to demand shocks like the COVID-19 pandemic. This project applies Random Forest regression, Lasso regression, and STL time series decomposition to monthly border crossing records from 1996 to the present.

**Key questions answered:**
- Which ports and transport modes drive the highest volumes?
- How did COVID-19 disrupt cross-border traffic and which modes recovered fastest?
- Can machine learning outperform naive baselines for monthly traffic forecasting?
- What seasonal patterns characterize pedestrian flows at the US-Mexico vs US-Canada borders?

## Dataset

**Source:** [Bureau of Transportation Statistics - Border Crossing Entry Data](https://www.bts.gov/topics/national-transportation-statistics/border-crossing-entry-data)

The BTS publishes monthly counts of border crossings at all US land ports. Each row represents a unique combination of port, measure (vehicle/pedestrian type), and month.

**Columns:**
| Column | Description |
|--------|-------------|
| `Port Name` | Name of the border crossing port |
| `State` | US state where the port is located |
| `Port Code` | BTS numeric port identifier |
| `Border` | `US-Canada Border` or `US-Mexico Border` |
| `Date` | Month and year (MM YYYY format) |
| `Measure` | Type of crossing (Trucks, Buses, Personal Vehicles, Pedestrians, etc.) |
| `Value` | Count of crossings for that port/measure/month |

**Measures included:**
- Trucks
- Buses
- Personal Vehicles
- Pedestrians
- Train Passengers
- Personal Vehicle Passengers
- Truck Containers Full
- Truck Containers Empty

## Methodology

### 1. Exploratory Data Analysis
- Volume trends by border, state, and top ports (1996-present)
- Mode breakdown: trucks vs buses vs pedestrians
- COVID-19 impact analysis: year-over-year drops and recovery trajectories (2019-2023)
- Seasonal decomposition visualizations

### 2. Feature Engineering
- Lag features (1, 3, 6, 12-month lags) to capture autocorrelation
- Rolling mean and standard deviation windows (3, 6, 12 months)
- Month-of-year and quarter dummy variables for seasonality
- COVID dummy variable (March 2020 - December 2021)
- Year-over-year growth rate
- Port-level and measure-level encoding

### 3. Machine Learning Models
- **Random Forest Regressor** - captures non-linear interactions between lag features and seasonal dummies; tuned via GridSearchCV
- **Lasso Regression** - regularized linear model; useful for feature selection and interpretability
- **Baseline** - naive persistence model (last observed value) for benchmarking

**Evaluation metrics:** MAE, RMSE, R² on held-out test set (last 24 months)

### 4. Time Series Decomposition
- **STL Decomposition** (Seasonal-Trend decomposition using LOESS) applied to monthly aggregates
- Reveals trend, seasonal, and residual components for each major crossing mode
- SARIMA forecasting for univariate monthly totals

## Key Findings

- **COVID shock**: Pedestrian crossings dropped ~70% in April 2020 vs April 2019; truck freight recovered to pre-COVID levels within 9 months while bus passengers lagged by 2+ years
- **Seasonality**: Mexican border pedestrian flows peak in July-August and December; Canadian crossings peak in summer months only
- **Top ports**: San Ysidro (CA), El Paso (TX), and Laredo (TX) account for the largest pedestrian and personal vehicle volumes; Laredo dominates commercial truck traffic
- **Random Forest** outperforms Lasso on truck forecasting (R² = 0.94 vs 0.88) due to non-linear seasonal patterns; Lasso performs comparably on pedestrian flows
- **Feature importance**: 12-month lag is the strongest predictor across all modes, confirming strong year-over-year seasonality

## Project Structure

```
border-crossing-prediction/
├── README.md
├── requirements.txt
├── main.py                    # CLI entrypoint
├── generate_sample_data.py    # Generate realistic BTS-format sample data
├── .gitignore
├── data/
│   └── README.md              # Data source documentation
└── src/
    ├── data_loader.py         # Load and parse BTS CSV data
    ├── eda.py                 # Exploratory data analysis
    ├── preprocessing.py       # Feature engineering pipeline
    ├── models.py              # Random Forest and Lasso models
    ├── time_series.py         # STL decomposition and SARIMA
    └── visualizations.py      # Plotly interactive charts
```

## Installation

```bash
# Clone the repository
git clone https://github.com/AbhishekPotpally/border-crossing-prediction.git
cd border-crossing-prediction

# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Quick Start with Sample Data

Generate realistic sample data and run the full pipeline:

```bash
# Generate sample data (mimics BTS format)
python generate_sample_data.py

# Run the full pipeline
python main.py --all

# Run specific steps
python main.py --eda
python main.py --preprocess
python main.py --models
python main.py --timeseries
```

### Using Real BTS Data

1. Download the dataset from [BTS Border Crossing Entry Data](https://www.bts.gov/topics/national-transportation-statistics/border-crossing-entry-data)
2. Save the CSV to `data/Border_Crossing_Entry_Data.csv`
3. Run `python main.py --all`

### CLI Options

```
python main.py [OPTIONS]

Options:
  --all          Run full pipeline (EDA + preprocessing + models + time series)
  --eda          Run exploratory data analysis only
  --preprocess   Run feature engineering only
  --models       Train and evaluate ML models only
  --timeseries   Run STL decomposition and SARIMA only
  --data PATH    Path to CSV file (default: data/Border_Crossing_Entry_Data.csv)
  --measure STR  Filter to a specific measure (e.g., "Trucks", "Pedestrians")
  --border STR   Filter to a specific border ("US-Mexico Border" or "US-Canada Border")
  --output DIR   Directory for saving charts (default: outputs/)
```

## Tech Stack

| Category | Libraries |
|----------|-----------|
| Data manipulation | `pandas`, `numpy` |
| Machine learning | `scikit-learn` (Random Forest, Lasso, GridSearchCV) |
| Time series | `statsmodels` (STL, SARIMA) |
| Visualization | `plotly`, `matplotlib`, `seaborn` |
| Utilities | `joblib`, `scipy`, `tqdm` |

## Author

**Abhishek Potpally**  
Data Science Portfolio Project
