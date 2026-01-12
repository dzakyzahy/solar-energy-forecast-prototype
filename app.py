#!/usr/bin/env python3
"""
Streamlit Dashboard for Solar Energy Forecasting AI
=====================================================

Interactive web interface for solar forecasting:
- Upload custom data or use sample
- Configure model and panel parameters
- View real-time predictions and visualizations
- Download results

Usage:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import sys
from io import StringIO

# Import project modules
from src.data_loader import load_solar_data
from src.feature_engineering import engineer_all_features, prepare_train_test_split
from src.models import SolarForecastingModels
from src.evaluation import evaluate_models, calculate_all_metrics
from src.power_estimation import create_power_forecast, calculate_daily_energy
from src.explainability import get_feature_importance

# Page configuration
st.set_page_config(
    page_title="☀️ Solar Energy Forecasting AI",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #FF8C00;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
        padding: 1rem;
        color: white;
    }
    .stMetric {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)


def create_ghi_plot(timestamps, actual, predicted, model_name):
    """Create interactive GHI comparison plot."""
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=timestamps, y=actual,
        mode='lines', name='Actual GHI',
        line=dict(color='#2C3E50', width=1.5)
    ))
    
    fig.add_trace(go.Scatter(
        x=timestamps, y=predicted,
        mode='lines', name='Predicted GHI',
        line=dict(color='#FFB627', width=1.5)
    ))
    
    fig.update_layout(
        title=f'Solar Irradiance Forecast - {model_name}',
        xaxis_title='Date',
        yaxis_title='GHI (W/m²)',
        hovermode='x unified',
        template='plotly_white',
        height=400
    )
    
    return fig


def create_scatter_plot(actual, predicted, r2):
    """Create prediction scatter plot."""
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=actual, y=predicted,
        mode='markers',
        marker=dict(color='#3498DB', size=4, opacity=0.5),
        name='Predictions'
    ))
    
    max_val = max(actual.max(), predicted.max())
    fig.add_trace(go.Scatter(
        x=[0, max_val], y=[0, max_val],
        mode='lines',
        line=dict(color='black', dash='dash', width=2),
        name='Perfect Prediction'
    ))
    
    fig.update_layout(
        title=f'Prediction Accuracy (R² = {r2:.4f})',
        xaxis_title='Actual GHI (W/m²)',
        yaxis_title='Predicted GHI (W/m²)',
        template='plotly_white',
        height=400
    )
    
    return fig


def create_error_distribution(errors):
    """Create error distribution histogram."""
    fig = go.Figure()
    
    fig.add_trace(go.Histogram(
        x=errors,
        nbinsx=50,
        marker_color='#FFB627',
        opacity=0.8
    ))
    
    fig.add_vline(x=0, line_dash="dash", line_color="black")
    fig.add_vline(x=np.mean(errors), line_dash="dash", line_color="red",
                  annotation_text=f"Mean: {np.mean(errors):.1f}")
    
    fig.update_layout(
        title='Prediction Error Distribution',
        xaxis_title='Error (W/m²)',
        yaxis_title='Frequency',
        template='plotly_white',
        height=350
    )
    
    return fig


def create_feature_importance_plot(importance_df, top_n=15):
    """Create feature importance bar chart."""
    top_features = importance_df.head(top_n).iloc[::-1]
    
    fig = go.Figure(go.Bar(
        x=top_features['importance_pct'],
        y=top_features['feature'],
        orientation='h',
        marker_color='#FFB627'
    ))
    
    fig.update_layout(
        title=f'Top {top_n} Feature Importance',
        xaxis_title='Importance (%)',
        yaxis_title='Feature',
        template='plotly_white',
        height=450
    )
    
    return fig


def create_power_forecast_plot(forecast_df):
    """Create power forecast with uncertainty."""
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=forecast_df['timestamp'],
        y=forecast_df['power_upper_w'] / 1000,
        mode='lines',
        line=dict(width=0),
        showlegend=False
    ))
    
    fig.add_trace(go.Scatter(
        x=forecast_df['timestamp'],
        y=forecast_df['power_lower_w'] / 1000,
        mode='lines',
        line=dict(width=0),
        fill='tonexty',
        fillcolor='rgba(255, 182, 39, 0.3)',
        name='95% CI'
    ))
    
    fig.add_trace(go.Scatter(
        x=forecast_df['timestamp'],
        y=forecast_df['power_w'] / 1000,
        mode='lines',
        line=dict(color='#FF8C00', width=2),
        name='Predicted Power'
    ))
    
    fig.update_layout(
        title='Solar Power Forecast',
        xaxis_title='Date',
        yaxis_title='Power (kW)',
        template='plotly_white',
        height=400
    )
    
    return fig


def main():
    # Header
    st.markdown('<h1 class="main-header">☀️ Solar Energy Forecasting AI</h1>', unsafe_allow_html=True)
    st.markdown("""
    <p style="text-align: center; color: #666;">
    Predict solar irradiance and energy output using machine learning
    </p>
    """, unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.header("⚙️ Configuration")
    
    # Data source
    st.sidebar.subheader("📂 Data Source")
    data_option = st.sidebar.radio(
        "Choose data source:",
        ["Use Sample Data", "Upload CSV"]
    )
    
    data_path = None
    uploaded_df = None
    
    if data_option == "Upload CSV":
        uploaded_file = st.sidebar.file_uploader("Upload solar data CSV", type=['csv'])
        if uploaded_file:
            uploaded_df = pd.read_csv(uploaded_file)
            st.sidebar.success(f"✅ Loaded {len(uploaded_df)} rows")
    else:
        data_path = "data/sample_solar_data.csv"
        if not os.path.exists(data_path):
            st.sidebar.warning("⚠️ Sample data not found. Run `python generate_sample_data.py` first.")
    
    # Model configuration
    st.sidebar.subheader("🤖 Model Settings")
    selected_models = st.sidebar.multiselect(
        "Select models to train:",
        ['Linear Regression', 'Random Forest', 'Gradient Boosting'],
        default=['Random Forest', 'Gradient Boosting']
    )
    
    test_size = st.sidebar.slider("Test set size", 0.1, 0.4, 0.2, 0.05)
    
    # Panel configuration
    st.sidebar.subheader("⚡ Solar Panel Settings")
    n_panels = st.sidebar.number_input("Number of panels", 1, 100, 10)
    panel_efficiency = st.sidebar.slider("Panel efficiency (%)", 10, 25, 18) / 100
    panel_area = st.sidebar.number_input("Panel area (m²)", 0.5, 3.0, 1.6, 0.1)
    
    # Run button
    run_forecast = st.sidebar.button("🚀 Run Forecast", type="primary")
    
    if run_forecast:
        # Check data availability
        if data_option == "Use Sample Data" and not os.path.exists(data_path):
            st.error("❌ Sample data not found. Please generate it first.")
            st.code("python generate_sample_data.py", language="bash")
            return
        
        if data_option == "Upload CSV" and uploaded_df is None:
            st.error("❌ Please upload a CSV file.")
            return
        
        # Run pipeline
        with st.spinner("🔄 Loading and processing data..."):
            try:
                if uploaded_df is not None:
                    # Save temp file for processing
                    temp_path = "/tmp/uploaded_solar_data.csv"
                    uploaded_df.to_csv(temp_path, index=False)
                    df = load_solar_data(temp_path)
                else:
                    df = load_solar_data(data_path)
                
                st.success(f"✅ Loaded {len(df)} records")
            except Exception as e:
                st.error(f"❌ Error loading data: {e}")
                return
        
        # Feature engineering
        with st.spinner("🔧 Engineering features..."):
            df_features, feature_cols = engineer_all_features(df)
            X_train, X_test, y_train, y_test = prepare_train_test_split(
                df_features, feature_cols, 'ghi', test_size
            )
            test_timestamps = X_test.index
        
        # Model training
        with st.spinner("🤖 Training models..."):
            models = SolarForecastingModels(random_state=42)
            
            model_map = {
                'Linear Regression': 'linear_regression',
                'Random Forest': 'random_forest',
                'Gradient Boosting': 'gradient_boosting'
            }
            
            for model_name in selected_models:
                model_key = model_map[model_name]
                models.train_model(model_key, X_train, y_train)
        
        # Generate predictions
        predictions = models.predict_all(X_test)
        
        # Evaluate
        comparison_df = evaluate_models(predictions, y_test.values)
        best_model_key = comparison_df['avg_rank'].idxmin()
        best_predictions = predictions[best_model_key]
        best_rmse = comparison_df.loc[best_model_key, 'rmse']
        
        # Display results
        st.header("📊 Results")
        
        # Metrics row
        col1, col2, col3, col4 = st.columns(4)
        
        metrics = comparison_df.loc[best_model_key]
        col1.metric("Best Model", best_model_key.replace('_', ' ').title())
        col2.metric("MAE", f"{metrics['mae']:.2f} W/m²")
        col3.metric("RMSE", f"{metrics['rmse']:.2f} W/m²")
        col4.metric("R² Score", f"{metrics['r2']:.4f}")
        
        # Tabs for different views
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📈 Predictions", "📊 Model Comparison", "🔍 Explainability",
            "⚡ Energy Forecast", "💾 Download"
        ])
        
        with tab1:
            st.subheader("Actual vs Predicted Irradiance")
            fig_ghi = create_ghi_plot(
                test_timestamps, y_test.values, best_predictions,
                best_model_key.replace('_', ' ').title()
            )
            st.plotly_chart(fig_ghi, use_container_width=True)
            
            col1, col2 = st.columns(2)
            with col1:
                fig_scatter = create_scatter_plot(
                    y_test.values, best_predictions, metrics['r2']
                )
                st.plotly_chart(fig_scatter, use_container_width=True)
            
            with col2:
                errors = best_predictions - y_test.values
                fig_error = create_error_distribution(errors)
                st.plotly_chart(fig_error, use_container_width=True)
        
        with tab2:
            st.subheader("Model Comparison")
            
            # Comparison table
            display_df = comparison_df[['mae', 'rmse', 'r2', 'mape']].copy()
            display_df.columns = ['MAE (W/m²)', 'RMSE (W/m²)', 'R²', 'MAPE (%)']
            st.dataframe(display_df.style.highlight_min(subset=['MAE (W/m²)', 'RMSE (W/m²)', 'MAPE (%)'])
                        .highlight_max(subset=['R²']), use_container_width=True)
            
            # Bar chart comparison
            fig_compare = make_subplots(rows=1, cols=3, subplot_titles=('MAE', 'RMSE', 'R²'))
            
            models_list = comparison_df.index.tolist()
            colors = ['#3498DB', '#2ECC71', '#FF8C00']
            
            fig_compare.add_trace(
                go.Bar(x=models_list, y=comparison_df['mae'], marker_color=colors[0]),
                row=1, col=1
            )
            fig_compare.add_trace(
                go.Bar(x=models_list, y=comparison_df['rmse'], marker_color=colors[1]),
                row=1, col=2
            )
            fig_compare.add_trace(
                go.Bar(x=models_list, y=comparison_df['r2'], marker_color=colors[2]),
                row=1, col=3
            )
            
            fig_compare.update_layout(height=350, showlegend=False, template='plotly_white')
            st.plotly_chart(fig_compare, use_container_width=True)
        
        with tab3:
            st.subheader("Feature Importance")
            
            importance_df = models.get_feature_importance(best_model_key)
            
            if importance_df is not None and len(importance_df) > 0:
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    fig_importance = create_feature_importance_plot(importance_df)
                    st.plotly_chart(fig_importance, use_container_width=True)
                
                with col2:
                    st.markdown("### Top 10 Features")
                    for i, row in importance_df.head(10).iterrows():
                        st.write(f"**{i+1}. {row['feature']}**: {row['importance_pct']:.1f}%")
            else:
                st.info("Feature importance not available for this model type.")
        
        with tab4:
            st.subheader("Energy Production Forecast")
            
            # Create power forecast
            forecast_df = create_power_forecast(
                best_predictions, test_timestamps, best_rmse,
                panel_area=panel_area, efficiency=panel_efficiency,
                n_panels=n_panels
            )
            
            # Power forecast plot
            fig_power = create_power_forecast_plot(forecast_df)
            st.plotly_chart(fig_power, use_container_width=True)
            
            # Daily energy
            daily_energy = calculate_daily_energy(
                pd.Series(forecast_df['power_w'].values), test_timestamps
            )
            
            # Summary metrics
            col1, col2, col3 = st.columns(3)
            col1.metric("Total Energy", f"{daily_energy['energy_kwh'].sum():.1f} kWh")
            col2.metric("Average Daily", f"{daily_energy['energy_kwh'].mean():.2f} kWh")
            col3.metric("Peak Day", f"{daily_energy['energy_kwh'].max():.2f} kWh")
            
            # Daily bar chart
            fig_daily = px.bar(
                x=daily_energy.index, y=daily_energy['energy_kwh'],
                labels={'x': 'Date', 'y': 'Energy (kWh)'},
                title='Daily Energy Production'
            )
            fig_daily.update_traces(marker_color='#FFB627')
            fig_daily.update_layout(template='plotly_white', height=350)
            st.plotly_chart(fig_daily, use_container_width=True)
        
        with tab5:
            st.subheader("Download Results")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Model comparison CSV
                st.download_button(
                    "📥 Model Comparison (CSV)",
                    comparison_df.to_csv(),
                    "model_comparison.csv",
                    "text/csv"
                )
                
                # Power forecast CSV
                st.download_button(
                    "📥 Power Forecast (CSV)",
                    forecast_df.to_csv(index=False),
                    "power_forecast.csv",
                    "text/csv"
                )
            
            with col2:
                # Daily energy CSV
                st.download_button(
                    "📥 Daily Energy (CSV)",
                    daily_energy.to_csv(),
                    "daily_energy.csv",
                    "text/csv"
                )
                
                # Feature importance CSV
                if importance_df is not None:
                    st.download_button(
                        "📥 Feature Importance (CSV)",
                        importance_df.to_csv(index=False),
                        "feature_importance.csv",
                        "text/csv"
                    )
    
    else:
        # Show instructions when not running
        st.info("""
        👋 **Welcome to Solar Energy Forecasting AI!**
        
        This tool predicts solar irradiance and energy output using machine learning.
        
        **How to use:**
        1. Choose your data source (sample or upload)
        2. Configure model and panel settings in the sidebar
        3. Click **Run Forecast** to start
        
        **Features:**
        - Multiple ML models (Linear Regression, Random Forest, Gradient Boosting)
        - Interactive visualizations
        - Power estimation with uncertainty bounds
        - Downloadable results
        """)
        
        # Show example output
        st.subheader("📊 Example Output Preview")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Sample chart
            x = np.linspace(0, 24, 100)
            y = 800 * np.sin(np.pi * x / 24) ** 2
            y = np.maximum(y, 0)
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=x, y=y, mode='lines', 
                                    line=dict(color='#FFB627', width=2)))
            fig.update_layout(
                title='Sample Solar Irradiance Pattern',
                xaxis_title='Hour of Day',
                yaxis_title='GHI (W/m²)',
                template='plotly_white',
                height=300
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("""
            ### Key Metrics
            
            | Metric | Description |
            |--------|-------------|
            | **MAE** | Average prediction error |
            | **RMSE** | Error metric (penalizes large errors) |
            | **R²** | Model accuracy (0-1) |
            | **kWh** | Energy production |
            """)


if __name__ == "__main__":
    main()
