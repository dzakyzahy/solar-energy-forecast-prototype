#!/usr/bin/env python3
"""
Main Pipeline for Solar Energy Forecasting AI
==============================================

This script orchestrates the complete forecasting pipeline:
1. Load and validate data
2. Engineer features
3. Train models
4. Evaluate and compare
5. Generate power estimates
6. Create visualizations
7. Export results

Usage:
    python main.py                      # Use sample data
    python main.py --data path/to.csv   # Use custom data

Author: Solar AI Team
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
from datetime import datetime

# Import project modules
from src.data_loader import load_solar_data, get_data_summary
from src.feature_engineering import (
    engineer_all_features,
    prepare_train_test_split
)
from src.models import SolarForecastingModels
from src.evaluation import evaluate_models, analyze_errors, get_error_statistics_by_period
from src.power_estimation import (
    create_power_forecast,
    calculate_daily_energy,
    get_system_summary
)
from src.explainability import (
    get_feature_importance,
    explain_feature_contributions,
    generate_reliability_report
)
from src.visualizations import create_all_visualizations


def print_header():
    """Print application header."""
    print()
    print("╔" + "═" * 58 + "╗")
    print("║" + " " * 58 + "║")
    print("║     ☀️  SOLAR ENERGY FORECASTING AI  ☀️                 ║")
    print("║" + " " * 58 + "║")
    print("║     Predicting Solar Irradiance with Machine Learning  ║")
    print("║" + " " * 58 + "║")
    print("╚" + "═" * 58 + "╝")
    print()


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Solar Energy Forecasting AI'
    )
    parser.add_argument(
        '--data', '-d',
        type=str,
        default='data/sample_solar_data.csv',
        help='Path to input CSV file'
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        default='outputs',
        help='Output directory for results'
    )
    parser.add_argument(
        '--panels', '-p',
        type=int,
        default=10,
        help='Number of solar panels'
    )
    parser.add_argument(
        '--test-size',
        type=float,
        default=0.2,
        help='Proportion of data for testing'
    )
    
    return parser.parse_args()


def run_pipeline(data_path: str, output_dir: str, n_panels: int, test_size: float):
    """
    Execute the complete forecasting pipeline.
    
    Parameters
    ----------
    data_path : str
        Path to input data file.
    output_dir : str
        Directory for outputs.
    n_panels : int
        Number of solar panels.
    test_size : float
        Test set proportion.
    """
    print_header()
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # =========================================
    # STEP 1: LOAD DATA
    # =========================================
    print("\n" + "=" * 50)
    print("📂 STEP 1: LOADING DATA")
    print("=" * 50)
    
    df = load_solar_data(data_path)
    summary = get_data_summary(df)
    
    print(f"\n📊 Data Summary:")
    print(f"   • Records: {summary['n_records']}")
    print(f"   • Date Range: {summary['date_range'][0]} to {summary['date_range'][1]}")
    print(f"   • Columns: {summary['columns']}")
    
    # =========================================
    # STEP 2: FEATURE ENGINEERING
    # =========================================
    print("\n" + "=" * 50)
    print("🔧 STEP 2: FEATURE ENGINEERING")
    print("=" * 50)
    
    df_features, feature_cols = engineer_all_features(df)
    
    # =========================================
    # STEP 3: TRAIN-TEST SPLIT
    # =========================================
    print("\n" + "=" * 50)
    print("✂️ STEP 3: TRAIN-TEST SPLIT")
    print("=" * 50)
    
    X_train, X_test, y_train, y_test = prepare_train_test_split(
        df_features, feature_cols, 'ghi', test_size
    )
    
    test_timestamps = X_test.index
    
    # =========================================
    # STEP 4: TRAIN MODELS
    # =========================================
    print("\n" + "=" * 50)
    print("🤖 STEP 4: TRAINING MODELS")
    print("=" * 50)
    
    models = SolarForecastingModels(random_state=42)
    models.train_all(X_train, y_train)
    
    # =========================================
    # STEP 5: GENERATE PREDICTIONS
    # =========================================
    print("\n" + "=" * 50)
    print("🎯 STEP 5: GENERATING PREDICTIONS")
    print("=" * 50)
    
    predictions = models.predict_all(X_test)
    
    for name, pred in predictions.items():
        print(f"   • {name}: {len(pred)} predictions generated")
    
    # =========================================
    # STEP 6: EVALUATE MODELS
    # =========================================
    comparison_df = evaluate_models(predictions, y_test.values)
    
    # Find best model
    best_model_key = comparison_df['avg_rank'].idxmin()
    best_predictions = predictions[best_model_key]
    best_rmse = comparison_df.loc[best_model_key, 'rmse']
    
    # =========================================
    # STEP 7: FEATURE IMPORTANCE & EXPLAINABILITY
    # =========================================
    print("\n" + "=" * 50)
    print("🔍 STEP 7: MODEL EXPLAINABILITY")
    print("=" * 50)
    
    # Get feature importance from best model
    importance_df = models.get_feature_importance(best_model_key)
    
    if importance_df is not None and len(importance_df) > 0:
        explanation = explain_feature_contributions(importance_df)
        print(explanation)
    
    # Error analysis
    error_df = analyze_errors(y_test.values, best_predictions, test_timestamps)
    error_stats = get_error_statistics_by_period(error_df)
    
    # Reliability report
    reliability_report = generate_reliability_report(
        y_test.values, best_predictions, test_timestamps, importance_df
    )
    print(reliability_report)
    
    # =========================================
    # STEP 8: POWER ESTIMATION
    # =========================================
    print("\n" + "=" * 50)
    print("⚡ STEP 8: POWER ESTIMATION")
    print("=" * 50)
    
    # Create power forecast
    forecast_df = create_power_forecast(
        best_predictions,
        test_timestamps,
        best_rmse,
        panel_area=1.6,
        efficiency=0.18,
        n_panels=n_panels
    )
    
    # Calculate daily energy
    daily_energy = calculate_daily_energy(
        pd.Series(forecast_df['power_w'].values),
        test_timestamps
    )
    
    # System summary
    system_summary = get_system_summary(daily_energy, n_panels, 1.6)
    
    print(f"\n⚡ System Configuration:")
    print(f"   • Number of Panels: {n_panels}")
    print(f"   • System Size: {system_summary['system_size_m2']:.1f} m²")
    print(f"\n📊 Energy Production Summary:")
    print(f"   • Total Energy: {system_summary['total_energy_kwh']:.1f} kWh")
    print(f"   • Average Daily: {system_summary['avg_daily_kwh']:.2f} kWh")
    print(f"   • Peak Day: {system_summary['peak_daily_kwh']:.2f} kWh")
    
    # =========================================
    # STEP 9: GENERATE VISUALIZATIONS
    # =========================================
    saved_plots = create_all_visualizations(
        y_true=y_test.values,
        y_pred=best_predictions,
        timestamps=test_timestamps,
        importance_df=importance_df if importance_df is not None else pd.DataFrame(),
        comparison_df=comparison_df,
        forecast_df=forecast_df,
        daily_df=daily_energy,
        output_dir=output_dir
    )
    
    # =========================================
    # STEP 10: EXPORT RESULTS
    # =========================================
    print("\n" + "=" * 50)
    print("💾 STEP 10: EXPORTING RESULTS")
    print("=" * 50)
    
    # Save comparison table
    comparison_path = os.path.join(output_dir, 'model_comparison.csv')
    comparison_df.to_csv(comparison_path)
    print(f"   → Saved: {comparison_path}")
    
    # Save forecast results
    forecast_path = os.path.join(output_dir, 'power_forecast.csv')
    forecast_df.to_csv(forecast_path, index=False)
    print(f"   → Saved: {forecast_path}")
    
    # Save daily energy
    daily_path = os.path.join(output_dir, 'daily_energy.csv')
    daily_energy.to_csv(daily_path)
    print(f"   → Saved: {daily_path}")
    
    # Save feature importance
    if importance_df is not None and len(importance_df) > 0:
        importance_path = os.path.join(output_dir, 'feature_importance.csv')
        importance_df.to_csv(importance_path, index=False)
        print(f"   → Saved: {importance_path}")
    
    # =========================================
    # FINAL SUMMARY
    # =========================================
    print("\n" + "=" * 60)
    print("✅ SOLAR FORECASTING PIPELINE COMPLETE")
    print("=" * 60)
    print(f"""
📈 Best Model: {best_model_key}
   • MAE:  {comparison_df.loc[best_model_key, 'mae']:.2f} W/m²
   • RMSE: {comparison_df.loc[best_model_key, 'rmse']:.2f} W/m²
   • R²:   {comparison_df.loc[best_model_key, 'r2']:.4f}

⚡ Energy Forecast ({n_panels} panels):
   • Average Daily: {system_summary['avg_daily_kwh']:.2f} kWh
   • Total Period:  {system_summary['total_energy_kwh']:.1f} kWh

📁 Results saved to: {output_dir}/
""")
    
    return {
        'comparison_df': comparison_df,
        'forecast_df': forecast_df,
        'daily_energy': daily_energy,
        'importance_df': importance_df,
        'best_model': best_model_key,
        'system_summary': system_summary
    }


if __name__ == "__main__":
    args = parse_arguments()
    
    results = run_pipeline(
        data_path=args.data,
        output_dir=args.output,
        n_panels=args.panels,
        test_size=args.test_size
    )
