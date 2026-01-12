# ☀️ Solar Energy Forecasting AI

A scientifically grounded, explainable AI system for short-term solar energy forecasting using classical machine learning techniques.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![ML](https://img.shields.io/badge/ML-Scikit--Learn-orange.svg)

## 🎯 Overview

This project predicts solar irradiance (GHI - Global Horizontal Irradiance) and converts predictions to power output estimates. It's designed for integration into energy planning systems, grid optimization, and renewable energy research.

### Key Features

- **Multiple ML Models**: Linear Regression, Random Forest, Gradient Boosting
- **Robust Feature Engineering**: Temporal, cyclical, lag, and rolling features
- **Power Estimation**: Convert irradiance to kWh with uncertainty bounds
- **Explainability**: Feature importance and error analysis
- **Publication-Quality Visualizations**: Modern, clean plots
- **Streamlit Dashboard**: Interactive web interface (optional)

## 📁 Project Structure

```
solar-forecasting-ai/
├── src/
│   ├── __init__.py
│   ├── data_loader.py          # CSV loading, validation, cleaning
│   ├── feature_engineering.py  # Temporal & lag features
│   ├── models.py               # ML model implementations
│   ├── evaluation.py           # Metrics calculation
│   ├── power_estimation.py     # GHI → Power conversion
│   ├── explainability.py       # Feature importance & diagnostics
│   └── visualizations.py       # All plotting functions
├── data/
│   └── sample_solar_data.csv   # Example dataset
├── outputs/                    # Generated plots and results
├── app.py                      # Streamlit dashboard
├── main.py                     # Main pipeline script
├── generate_sample_data.py     # Dataset generator
├── requirements.txt
├── README.md
└── SCIENCE.md                  # Scientific documentation
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone or navigate to the project
cd solar-forecasting-ai

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. Generate Sample Data

```bash
python generate_sample_data.py
```

This creates a realistic synthetic dataset with 1 year of hourly data.

### 3. Run the Pipeline

```bash
# With sample data
python main.py

# With custom data
python main.py --data path/to/your/data.csv

# Specify number of panels
python main.py --panels 20

# Full options
python main.py --data data/solar.csv --output results --panels 15 --test-size 0.25
```

### 4. Launch Streamlit Dashboard (Optional)

```bash
streamlit run app.py
```

## 📊 Input Data Format

Your CSV file should contain:

| Column | Required | Description | Unit |
|--------|----------|-------------|------|
| `datetime` | ✅ | Timestamp | ISO format |
| `ghi` | ✅ | Global Horizontal Irradiance | W/m² |
| `temperature` | ❌ | Air temperature | °C |
| `humidity` | ❌ | Relative humidity | % |
| `cloud_cover` | ❌ | Cloud coverage | % |

### Example:

```csv
datetime,ghi,temperature,humidity,cloud_cover
2024-01-01 00:00:00,0,25.3,78.2,45.0
2024-01-01 01:00:00,0,24.8,80.1,42.5
2024-01-01 06:00:00,125.5,26.1,72.3,30.0
...
```

## 🤖 Models

| Model | Description | Best For |
|-------|-------------|----------|
| **Linear Regression** | Simple baseline | Understanding linear relationships |
| **Random Forest** | Ensemble of trees | Handling non-linearity, feature importance |
| **Gradient Boosting** | Sequential ensemble | Maximum accuracy |

## 📈 Output

The pipeline generates:

1. **Visualizations** (in `outputs/`):
   - `actual_vs_predicted.png` - Time series comparison
   - `prediction_scatter.png` - Scatter plot with R²
   - `prediction_error.png` - Error distribution
   - `feature_importance.png` - Top 15 features
   - `model_comparison.png` - MAE, RMSE, R² comparison
   - `energy_forecast.png` - Power with uncertainty
   - `daily_energy.png` - Daily energy bars

2. **CSV Files**:
   - `model_comparison.csv` - Metrics for all models
   - `power_forecast.csv` - Hourly power predictions
   - `daily_energy.csv` - Daily energy aggregation
   - `feature_importance.csv` - Feature rankings

## ⚡ Power Estimation

The system converts predicted irradiance to power using:

```
P = GHI × A × η × (1 - losses)
```

Where:
- **GHI** = Predicted solar irradiance (W/m²)
- **A** = Panel area (default: 1.6 m²)
- **η** = Panel efficiency (default: 18%)
- **losses** = System losses (default: 15%)

## 🔍 Explainability

The system provides:

- **Feature Importance**: Which variables matter most
- **Error Analysis**: When and why errors occur
- **Reliability Assessment**: Model limitations and confidence

## 🧪 Evaluation Metrics

| Metric | Description | Interpretation |
|--------|-------------|----------------|
| **MAE** | Mean Absolute Error | Average error in W/m² |
| **RMSE** | Root Mean Square Error | Penalizes large errors |
| **R²** | Coefficient of Determination | % variance explained |
| **MAPE** | Mean Absolute % Error | Relative error |

## ⚠️ Important Notes

1. **No Data Leakage**: Train-test split respects time order (no shuffling)
2. **Nighttime Handling**: Zero GHI at night is natural and handled
3. **Edge Cases**: Negative predictions clipped to zero
4. **Missing Data**: Handled via interpolation

## 🔮 Future Integration

This system is designed for:
- Energy dispatch optimization
- Storage planning
- Hybrid solar-wind systems
- Grid simulation
- Game & simulation engines

## 📚 Scientific Background

See [SCIENCE.md](SCIENCE.md) for detailed scientific documentation.

## 📄 License

MIT License - See LICENSE file for details.

## 👥 Authors

Solar AI Team

---

*Built with ❤️ for renewable energy research*
