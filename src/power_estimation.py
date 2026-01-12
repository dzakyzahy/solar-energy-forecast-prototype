"""
Power Estimation Module for Solar Energy Forecasting AI
========================================================

Convert predicted solar irradiance to power output using:
P = GHI × A × η

Where:
- GHI = Global Horizontal Irradiance (W/m²)
- A = Panel area (m²)
- η = System efficiency (0-1)
"""

import numpy as np
import pandas as pd
from typing import Tuple, Optional


# Default solar panel parameters
DEFAULT_PANEL_AREA = 1.6  # m² (typical residential panel)
DEFAULT_EFFICIENCY = 0.18  # 18% efficiency (typical monocrystalline)
DEFAULT_SYSTEM_LOSSES = 0.15  # 15% losses (inverter, wiring, dust)


def estimate_power(
    ghi: np.ndarray,
    panel_area: float = DEFAULT_PANEL_AREA,
    efficiency: float = DEFAULT_EFFICIENCY,
    system_losses: float = DEFAULT_SYSTEM_LOSSES,
    n_panels: int = 1
) -> np.ndarray:
    """
    Convert GHI to power output.
    
    P = GHI × A × η × (1 - losses) × n_panels
    
    Parameters
    ----------
    ghi : np.ndarray
        Global Horizontal Irradiance in W/m².
    panel_area : float
        Area of single panel in m².
    efficiency : float
        Panel efficiency (0-1).
    system_losses : float
        System losses factor (0-1).
    n_panels : int
        Number of panels.
    
    Returns
    -------
    np.ndarray
        Power output in Watts.
    """
    effective_efficiency = efficiency * (1 - system_losses)
    power = ghi * panel_area * effective_efficiency * n_panels
    return np.maximum(power, 0)


def calculate_hourly_energy(power_watts: np.ndarray, hours: float = 1.0) -> np.ndarray:
    """
    Calculate energy from power (assuming hourly data).
    
    Energy (Wh) = Power (W) × Time (h)
    
    Parameters
    ----------
    power_watts : np.ndarray
        Power in Watts.
    hours : float
        Time interval in hours.
    
    Returns
    -------
    np.ndarray
        Energy in Watt-hours.
    """
    return power_watts * hours


def calculate_daily_energy(
    power_series: pd.Series,
    timestamps: pd.DatetimeIndex
) -> pd.DataFrame:
    """
    Aggregate hourly power to daily energy.
    
    Parameters
    ----------
    power_series : pd.Series
        Hourly power values in Watts.
    timestamps : pd.DatetimeIndex
        Timestamps for each power value.
    
    Returns
    -------
    pd.DataFrame
        Daily energy aggregation in kWh.
    """
    df = pd.DataFrame({'power_w': power_series, 'timestamp': timestamps})
    df['date'] = df['timestamp'].dt.date
    
    daily = df.groupby('date').agg({
        'power_w': ['sum', 'mean', 'max']
    })
    daily.columns = ['energy_wh', 'avg_power_w', 'peak_power_w']
    daily['energy_kwh'] = daily['energy_wh'] / 1000
    
    return daily


def calculate_uncertainty_bounds(
    predictions: np.ndarray,
    model_rmse: float,
    confidence: float = 0.95
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calculate prediction uncertainty bounds.
    
    Uses RMSE-based confidence intervals.
    
    Parameters
    ----------
    predictions : np.ndarray
        Point predictions.
    model_rmse : float
        Model RMSE from evaluation.
    confidence : float
        Confidence level (default 95%).
    
    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        Lower and upper bounds.
    """
    # Z-score for confidence level
    z_scores = {0.90: 1.645, 0.95: 1.96, 0.99: 2.576}
    z = z_scores.get(confidence, 1.96)
    
    margin = z * model_rmse
    lower = np.maximum(predictions - margin, 0)
    upper = predictions + margin
    
    return lower, upper


def create_power_forecast(
    ghi_predictions: np.ndarray,
    timestamps: pd.DatetimeIndex,
    model_rmse: float,
    panel_area: float = DEFAULT_PANEL_AREA,
    efficiency: float = DEFAULT_EFFICIENCY,
    n_panels: int = 10
) -> pd.DataFrame:
    """
    Create complete power forecast with uncertainty.
    
    Parameters
    ----------
    ghi_predictions : np.ndarray
        Predicted GHI values.
    timestamps : pd.DatetimeIndex
        Timestamps for predictions.
    model_rmse : float
        Model RMSE for uncertainty.
    panel_area : float
        Panel area in m².
    efficiency : float
        Panel efficiency.
    n_panels : int
        Number of panels.
    
    Returns
    -------
    pd.DataFrame
        Complete power forecast.
    """
    # Calculate power
    power = estimate_power(ghi_predictions, panel_area, efficiency, n_panels=n_panels)
    
    # Calculate uncertainty bounds for GHI
    ghi_lower, ghi_upper = calculate_uncertainty_bounds(ghi_predictions, model_rmse)
    power_lower = estimate_power(ghi_lower, panel_area, efficiency, n_panels=n_panels)
    power_upper = estimate_power(ghi_upper, panel_area, efficiency, n_panels=n_panels)
    
    # Create forecast DataFrame
    forecast = pd.DataFrame({
        'timestamp': timestamps,
        'ghi_predicted': ghi_predictions,
        'ghi_lower': ghi_lower,
        'ghi_upper': ghi_upper,
        'power_w': power,
        'power_lower_w': power_lower,
        'power_upper_w': power_upper,
        'energy_wh': calculate_hourly_energy(power)
    })
    
    return forecast


def get_system_summary(
    daily_energy: pd.DataFrame,
    n_panels: int,
    panel_area: float
) -> dict:
    """
    Generate system performance summary.
    
    Parameters
    ----------
    daily_energy : pd.DataFrame
        Daily energy data.
    n_panels : int
        Number of panels.
    panel_area : float
        Panel area in m².
    
    Returns
    -------
    dict
        System performance metrics.
    """
    total_area = n_panels * panel_area
    
    summary = {
        'system_size_m2': total_area,
        'n_panels': n_panels,
        'total_energy_kwh': daily_energy['energy_kwh'].sum(),
        'avg_daily_kwh': daily_energy['energy_kwh'].mean(),
        'peak_daily_kwh': daily_energy['energy_kwh'].max(),
        'capacity_factor': daily_energy['energy_kwh'].mean() / (total_area * 1000 / 1000 * 24) * 100
    }
    
    return summary


if __name__ == "__main__":
    print("Power Estimation Module - Ready")
