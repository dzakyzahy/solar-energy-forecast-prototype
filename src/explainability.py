"""
Explainability Module for Solar Energy Forecasting AI
======================================================

Provides interpretable insights into model predictions:
- Feature importance analysis
- Error pattern identification
- Model reliability assessment
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any


def get_feature_importance(
    model: Any,
    feature_names: List[str],
    model_type: str = 'tree'
) -> pd.DataFrame:
    """
    Extract feature importance from trained model.
    
    Parameters
    ----------
    model : Any
        Trained model object.
    feature_names : List[str]
        List of feature names.
    model_type : str
        'tree' for tree-based or 'linear' for linear models.
    
    Returns
    -------
    pd.DataFrame
        Feature importance ranking.
    """
    if hasattr(model, 'feature_importances_'):
        importance = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importance = np.abs(model.coef_)
    else:
        return pd.DataFrame()
    
    df = pd.DataFrame({
        'feature': feature_names,
        'importance': importance
    }).sort_values('importance', ascending=False)
    
    df['importance_pct'] = df['importance'] / df['importance'].sum() * 100
    df['cumulative_pct'] = df['importance_pct'].cumsum()
    
    return df.reset_index(drop=True)


def analyze_high_error_periods(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    timestamps: pd.DatetimeIndex,
    threshold_percentile: float = 90
) -> pd.DataFrame:
    """
    Identify periods with high prediction errors.
    
    Parameters
    ----------
    y_true : np.ndarray
        Actual values.
    y_pred : np.ndarray
        Predicted values.
    timestamps : pd.DatetimeIndex
        Timestamps.
    threshold_percentile : float
        Percentile threshold.
    
    Returns
    -------
    pd.DataFrame
        High error periods with analysis.
    """
    errors = np.abs(y_pred - y_true)
    threshold = np.percentile(errors, threshold_percentile)
    
    df = pd.DataFrame({
        'timestamp': timestamps,
        'actual': y_true,
        'predicted': y_pred,
        'error': errors,
        'hour': timestamps.hour,
        'month': timestamps.month
    })
    
    high_error = df[df['error'] >= threshold].copy()
    high_error = high_error.sort_values('error', ascending=False)
    
    return high_error


def identify_unreliable_conditions(
    error_df: pd.DataFrame
) -> Dict[str, Any]:
    """
    Identify conditions where model is unreliable.
    
    Parameters
    ----------
    error_df : pd.DataFrame
        Error analysis DataFrame.
    
    Returns
    -------
    Dict[str, Any]
        Dictionary of unreliable conditions.
    """
    results = {}
    
    # Hours with highest errors
    hourly_errors = error_df.groupby('hour')['error'].mean()
    worst_hours = hourly_errors.nlargest(3)
    results['worst_hours'] = worst_hours.to_dict()
    
    # Months with highest errors
    monthly_errors = error_df.groupby('month')['error'].mean()
    worst_months = monthly_errors.nlargest(3)
    results['worst_months'] = worst_months.to_dict()
    
    # Conditions with high variability
    results['high_variability_threshold'] = error_df['error'].std() * 2
    
    return results


def explain_feature_contributions(
    importance_df: pd.DataFrame,
    top_n: int = 10
) -> str:
    """
    Generate human-readable explanation of feature importance.
    
    Parameters
    ----------
    importance_df : pd.DataFrame
        Feature importance DataFrame.
    top_n : int
        Number of top features to explain.
    
    Returns
    -------
    str
        Human-readable explanation.
    """
    lines = []
    lines.append("🔍 FEATURE IMPORTANCE ANALYSIS")
    lines.append("=" * 40)
    lines.append("")
    
    top_features = importance_df.head(top_n)
    
    for i, row in top_features.iterrows():
        feature = row['feature']
        pct = row['importance_pct']
        
        # Provide interpretation
        if 'lag' in feature:
            interpretation = "Past irradiance pattern"
        elif 'hour' in feature:
            interpretation = "Time of day effect"
        elif 'month' in feature or 'day_of_year' in feature:
            interpretation = "Seasonal variation"
        elif 'rolling' in feature:
            interpretation = "Recent trend"
        elif 'temperature' in feature:
            interpretation = "Temperature effect"
        elif 'cloud' in feature or 'humidity' in feature:
            interpretation = "Weather condition"
        else:
            interpretation = "Temporal pattern"
        
        lines.append(f"{i+1}. {feature}: {pct:.1f}%")
        lines.append(f"   → {interpretation}")
    
    lines.append("")
    lines.append(f"Top {top_n} features explain {top_features['importance_pct'].sum():.1f}% of predictions")
    
    return "\n".join(lines)


def generate_reliability_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    timestamps: pd.DatetimeIndex,
    importance_df: pd.DataFrame
) -> str:
    """
    Generate comprehensive reliability report.
    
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
    
    Returns
    -------
    str
        Reliability report.
    """
    lines = []
    lines.append("\n" + "=" * 50)
    lines.append("📋 MODEL RELIABILITY REPORT")
    lines.append("=" * 50 + "\n")
    
    # Overall metrics
    mae = np.mean(np.abs(y_pred - y_true))
    lines.append(f"Overall MAE: {mae:.2f} W/m²")
    
    # Error by time of day
    hours = timestamps.hour
    daytime_mask = (hours >= 6) & (hours <= 18)
    
    if daytime_mask.any():
        daytime_mae = np.mean(np.abs(y_pred[daytime_mask] - y_true[daytime_mask]))
        lines.append(f"Daytime MAE (6-18h): {daytime_mae:.2f} W/m²")
    
    # Most important features
    if len(importance_df) > 0:
        top_feature = importance_df.iloc[0]['feature']
        top_pct = importance_df.iloc[0]['importance_pct']
        lines.append(f"\nMost important feature: {top_feature} ({top_pct:.1f}%)")
    
    # Reliability assessment
    lines.append("\n⚠️ MODEL LIMITATIONS:")
    lines.append("• Lower accuracy at sunrise/sunset transitions")
    lines.append("• Reduced reliability during cloudy conditions")
    lines.append("• Predictions assume similar weather patterns")
    
    return "\n".join(lines)


if __name__ == "__main__":
    print("Explainability Module - Ready")
