"""
Visualization Module for Solar Energy Forecasting AI
=====================================================

Publication-quality visualizations with renewable energy theme.
Uses Matplotlib and Plotly for static and interactive plots.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from typing import Dict, List, Optional, Tuple
import os

# Set publication-quality style
plt.style.use('seaborn-v0_8-whitegrid')

# Renewable energy color palette
COLORS = {
    'solar_gold': '#FFB627',
    'solar_orange': '#FF8C00',
    'sky_blue': '#4ECDC4',
    'forest_green': '#2ECC71',
    'deep_blue': '#3498DB',
    'purple': '#9B59B6',
    'dark_gray': '#2C3E50',
    'light_gray': '#ECF0F1',
    'error_red': '#E74C3C',
    'actual': '#2C3E50',
    'predicted': '#FFB627'
}


def setup_plot_style():
    """Configure matplotlib for publication-quality plots."""
    plt.rcParams.update({
        'figure.figsize': (12, 6),
        'figure.dpi': 100,
        'font.size': 11,
        'axes.titlesize': 14,
        'axes.labelsize': 12,
        'legend.fontsize': 10,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'lines.linewidth': 2,
        'axes.spines.top': False,
        'axes.spines.right': False,
    })


def plot_actual_vs_predicted(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    timestamps: pd.DatetimeIndex,
    model_name: str = 'Model',
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot actual vs predicted irradiance over time.
    
    Parameters
    ----------
    y_true : np.ndarray
        Actual GHI values.
    y_pred : np.ndarray
        Predicted GHI values.
    timestamps : pd.DatetimeIndex
        Timestamps.
    model_name : str
        Name of the model.
    save_path : str, optional
        Path to save figure.
    
    Returns
    -------
    plt.Figure
        Matplotlib figure.
    """
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(14, 6))
    
    # Plot actual and predicted
    ax.plot(timestamps, y_true, color=COLORS['actual'], 
            label='Actual GHI', alpha=0.8, linewidth=1.5)
    ax.plot(timestamps, y_pred, color=COLORS['predicted'], 
            label='Predicted GHI', alpha=0.8, linewidth=1.5)
    
    # Styling
    ax.set_xlabel('Date')
    ax.set_ylabel('GHI (W/m²)')
    ax.set_title(f'Solar Irradiance Forecast - {model_name}')
    ax.legend(loc='upper right')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"   → Saved: {save_path}")
    
    return fig


def plot_prediction_scatter(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = 'Model',
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Scatter plot of actual vs predicted values.
    
    Parameters
    ----------
    y_true : np.ndarray
        Actual values.
    y_pred : np.ndarray
        Predicted values.
    model_name : str
        Model name.
    save_path : str, optional
        Save path.
    
    Returns
    -------
    plt.Figure
        Matplotlib figure.
    """
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Scatter plot
    ax.scatter(y_true, y_pred, alpha=0.3, s=10, 
               c=COLORS['deep_blue'], edgecolors='none')
    
    # Perfect prediction line
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([0, max_val], [0, max_val], 'k--', 
            linewidth=2, label='Perfect Prediction')
    
    # Calculate R²
    r2 = 1 - np.sum((y_true - y_pred)**2) / np.sum((y_true - np.mean(y_true))**2)
    
    ax.set_xlabel('Actual GHI (W/m²)')
    ax.set_ylabel('Predicted GHI (W/m²)')
    ax.set_title(f'{model_name} - Prediction Accuracy (R² = {r2:.4f})')
    ax.legend()
    ax.set_aspect('equal', 'box')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"   → Saved: {save_path}")
    
    return fig


def plot_prediction_error(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    timestamps: pd.DatetimeIndex,
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot prediction error over time.
    
    Parameters
    ----------
    y_true : np.ndarray
        Actual values.
    y_pred : np.ndarray
        Predictions.
    timestamps : pd.DatetimeIndex
        Timestamps.
    save_path : str, optional
        Save path.
    
    Returns
    -------
    plt.Figure
        Matplotlib figure.
    """
    setup_plot_style()
    errors = y_pred - y_true
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    
    # Error over time
    ax1 = axes[0]
    ax1.fill_between(timestamps, errors, 0, 
                     where=(errors >= 0), color=COLORS['error_red'], alpha=0.5,
                     label='Over-prediction')
    ax1.fill_between(timestamps, errors, 0,
                     where=(errors < 0), color=COLORS['deep_blue'], alpha=0.5,
                     label='Under-prediction')
    ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax1.set_xlabel('Date')
    ax1.set_ylabel('Error (W/m²)')
    ax1.set_title('Prediction Error Over Time')
    ax1.legend()
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)
    
    # Error distribution
    ax2 = axes[1]
    ax2.hist(errors, bins=50, color=COLORS['solar_gold'], 
             edgecolor='white', alpha=0.8)
    ax2.axvline(x=0, color='black', linestyle='--', linewidth=1.5)
    ax2.axvline(x=np.mean(errors), color=COLORS['error_red'], 
                linestyle='--', linewidth=1.5, label=f'Mean: {np.mean(errors):.1f}')
    ax2.set_xlabel('Error (W/m²)')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Error Distribution')
    ax2.legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"   → Saved: {save_path}")
    
    return fig


def plot_feature_importance(
    importance_df: pd.DataFrame,
    top_n: int = 15,
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot feature importance for tree-based models.
    
    Parameters
    ----------
    importance_df : pd.DataFrame
        Feature importance data.
    top_n : int
        Number of features to show.
    save_path : str, optional
        Save path.
    
    Returns
    -------
    plt.Figure
        Matplotlib figure.
    """
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Get top features
    top_features = importance_df.head(top_n).iloc[::-1]
    
    # Horizontal bar chart
    bars = ax.barh(top_features['feature'], top_features['importance_pct'],
                   color=COLORS['solar_gold'], edgecolor=COLORS['solar_orange'])
    
    # Add value labels
    for bar, val in zip(bars, top_features['importance_pct']):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                f'{val:.1f}%', va='center', fontsize=9)
    
    ax.set_xlabel('Importance (%)')
    ax.set_ylabel('Feature')
    ax.set_title(f'Top {top_n} Feature Importance')
    ax.set_xlim(0, top_features['importance_pct'].max() * 1.15)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"   → Saved: {save_path}")
    
    return fig


def plot_energy_forecast(
    forecast_df: pd.DataFrame,
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot energy output forecast with uncertainty.
    
    Parameters
    ----------
    forecast_df : pd.DataFrame
        Forecast data with uncertainty bounds.
    save_path : str, optional
        Save path.
    
    Returns
    -------
    plt.Figure
        Matplotlib figure.
    """
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(14, 6))
    
    timestamps = forecast_df['timestamp']
    power = forecast_df['power_w'] / 1000  # kW
    power_lower = forecast_df['power_lower_w'] / 1000
    power_upper = forecast_df['power_upper_w'] / 1000
    
    # Uncertainty band
    ax.fill_between(timestamps, power_lower, power_upper,
                    color=COLORS['solar_gold'], alpha=0.3,
                    label='95% Confidence Interval')
    
    # Main prediction line
    ax.plot(timestamps, power, color=COLORS['solar_orange'],
            linewidth=2, label='Predicted Power')
    
    ax.set_xlabel('Date')
    ax.set_ylabel('Power (kW)')
    ax.set_title('Solar Power Forecast with Uncertainty')
    ax.legend()
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"   → Saved: {save_path}")
    
    return fig


def plot_model_comparison(
    comparison_df: pd.DataFrame,
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Bar chart comparing model metrics.
    
    Parameters
    ----------
    comparison_df : pd.DataFrame
        Model comparison data.
    save_path : str, optional
        Save path.
    
    Returns
    -------
    plt.Figure
        Matplotlib figure.
    """
    setup_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    models = comparison_df.index.tolist()
    colors = [COLORS['deep_blue'], COLORS['forest_green'], COLORS['solar_orange']]
    
    metrics = [('mae', 'MAE (W/m²)', 'Lower is better'),
               ('rmse', 'RMSE (W/m²)', 'Lower is better'),
               ('r2', 'R² Score', 'Higher is better')]
    
    for ax, (metric, label, note), color in zip(axes, metrics, colors):
        values = comparison_df[metric].values
        bars = ax.bar(models, values, color=color, edgecolor='white')
        
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=10)
        
        ax.set_ylabel(label)
        ax.set_title(f'{label}\n({note})')
        ax.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"   → Saved: {save_path}")
    
    return fig


def plot_daily_energy_bar(
    daily_df: pd.DataFrame,
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Bar chart of daily energy production.
    
    Parameters
    ----------
    daily_df : pd.DataFrame
        Daily energy data.
    save_path : str, optional
        Save path.
    
    Returns
    -------
    plt.Figure
        Matplotlib figure.
    """
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(14, 6))
    
    dates = pd.to_datetime(daily_df.index)
    energy = daily_df['energy_kwh']
    
    ax.bar(dates, energy, color=COLORS['solar_gold'], 
           edgecolor=COLORS['solar_orange'], alpha=0.8)
    
    # Add average line
    avg_energy = energy.mean()
    ax.axhline(y=avg_energy, color=COLORS['error_red'], 
               linestyle='--', linewidth=2, label=f'Average: {avg_energy:.1f} kWh')
    
    ax.set_xlabel('Date')
    ax.set_ylabel('Energy (kWh)')
    ax.set_title('Daily Solar Energy Production')
    ax.legend()
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"   → Saved: {save_path}")
    
    return fig


def create_all_visualizations(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    timestamps: pd.DatetimeIndex,
    importance_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    output_dir: str = 'outputs'
) -> Dict[str, str]:
    """
    Generate all visualizations and save to directory.
    
    Parameters
    ----------
    y_true : np.ndarray
        Actual values.
    y_pred : np.ndarray
        Predictions.
    timestamps : pd.DatetimeIndex
        Timestamps.
    importance_df : pd.DataFrame
        Feature importance.
    comparison_df : pd.DataFrame
        Model comparison.
    forecast_df : pd.DataFrame
        Power forecast.
    daily_df : pd.DataFrame
        Daily energy.
    output_dir : str
        Output directory.
    
    Returns
    -------
    Dict[str, str]
        Dictionary of saved file paths.
    """
    print("\n" + "=" * 50)
    print("📊 GENERATING VISUALIZATIONS")
    print("=" * 50 + "\n")
    
    os.makedirs(output_dir, exist_ok=True)
    saved_files = {}
    
    # 1. Actual vs Predicted
    path = os.path.join(output_dir, 'actual_vs_predicted.png')
    plot_actual_vs_predicted(y_true, y_pred, timestamps, 'Best Model', path)
    saved_files['actual_vs_predicted'] = path
    plt.close()
    
    # 2. Scatter plot
    path = os.path.join(output_dir, 'prediction_scatter.png')
    plot_prediction_scatter(y_true, y_pred, 'Best Model', path)
    saved_files['scatter'] = path
    plt.close()
    
    # 3. Error analysis
    path = os.path.join(output_dir, 'prediction_error.png')
    plot_prediction_error(y_true, y_pred, timestamps, path)
    saved_files['error'] = path
    plt.close()
    
    # 4. Feature importance
    if len(importance_df) > 0:
        path = os.path.join(output_dir, 'feature_importance.png')
        plot_feature_importance(importance_df, 15, path)
        saved_files['importance'] = path
        plt.close()
    
    # 5. Model comparison
    path = os.path.join(output_dir, 'model_comparison.png')
    plot_model_comparison(comparison_df, path)
    saved_files['comparison'] = path
    plt.close()
    
    # 6. Energy forecast
    path = os.path.join(output_dir, 'energy_forecast.png')
    plot_energy_forecast(forecast_df, path)
    saved_files['forecast'] = path
    plt.close()
    
    # 7. Daily energy
    path = os.path.join(output_dir, 'daily_energy.png')
    plot_daily_energy_bar(daily_df, path)
    saved_files['daily'] = path
    plt.close()
    
    print(f"\n✅ Generated {len(saved_files)} visualizations in '{output_dir}/'")
    
    return saved_files


if __name__ == "__main__":
    print("Visualization Module - Ready")
