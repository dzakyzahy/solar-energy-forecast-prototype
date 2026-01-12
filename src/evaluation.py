"""
Evaluation Module for Solar Energy Forecasting AI
==================================================

Metrics: MAE, RMSE, R², MAPE
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def calculate_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate Mean Absolute Error."""
    return mean_absolute_error(y_true, y_pred)


def calculate_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate Root Mean Square Error."""
    return np.sqrt(mean_squared_error(y_true, y_pred))


def calculate_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate R² Score."""
    return r2_score(y_true, y_pred)


def calculate_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate Mean Absolute Percentage Error."""
    mask = y_true != 0
    if mask.sum() == 0:
        return np.nan
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


def calculate_all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Calculate all evaluation metrics."""
    return {
        'mae': calculate_mae(y_true, y_pred),
        'rmse': calculate_rmse(y_true, y_pred),
        'r2': calculate_r2(y_true, y_pred),
        'mape': calculate_mape(y_true, y_pred)
    }


def evaluate_models(predictions: Dict[str, np.ndarray], y_true: np.ndarray) -> pd.DataFrame:
    """Evaluate multiple models and create comparison table."""
    print("\n" + "=" * 50)
    print("📊 MODEL EVALUATION")
    print("=" * 50 + "\n")
    
    results = []
    for model_name, y_pred in predictions.items():
        metrics = calculate_all_metrics(y_true, y_pred)
        metrics['model'] = model_name
        results.append(metrics)
        
        print(f"📈 {model_name}:")
        print(f"   • MAE:  {metrics['mae']:.2f} W/m²")
        print(f"   • RMSE: {metrics['rmse']:.2f} W/m²")
        print(f"   • R²:   {metrics['r2']:.4f}")
        print()
    
    comparison_df = pd.DataFrame(results).set_index('model')
    comparison_df['rank_mae'] = comparison_df['mae'].rank()
    comparison_df['rank_rmse'] = comparison_df['rmse'].rank()
    comparison_df['rank_r2'] = comparison_df['r2'].rank(ascending=False)
    comparison_df['avg_rank'] = (comparison_df['rank_mae'] + comparison_df['rank_rmse'] + comparison_df['rank_r2']) / 3
    
    best_model = comparison_df['avg_rank'].idxmin()
    print(f"🏆 Best Overall Model: {best_model}")
    
    return comparison_df


def analyze_errors(y_true: np.ndarray, y_pred: np.ndarray, timestamps: pd.DatetimeIndex) -> pd.DataFrame:
    """Perform detailed error analysis."""
    errors = y_pred - y_true
    error_df = pd.DataFrame({
        'timestamp': timestamps,
        'actual': y_true,
        'predicted': y_pred,
        'error': errors,
        'abs_error': np.abs(errors),
        'hour': timestamps.hour,
        'month': timestamps.month
    })
    return error_df


def get_error_statistics_by_period(error_df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Calculate error statistics grouped by time periods."""
    hourly_stats = error_df.groupby('hour')['abs_error'].agg(['mean', 'std']).round(2)
    monthly_stats = error_df.groupby('month')['abs_error'].agg(['mean', 'std']).round(2)
    return {'hourly': hourly_stats, 'monthly': monthly_stats}
