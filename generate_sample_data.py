#!/usr/bin/env python3
"""
Generate Sample Solar Dataset
==============================

Creates a realistic synthetic solar irradiance dataset for testing
and demonstration purposes.

The dataset includes:
- 1 year of hourly data
- GHI (Global Horizontal Irradiance)
- Temperature
- Humidity
- Cloud cover

Physical realism:
- GHI follows sun position (zero at night)
- Seasonal variations
- Weather correlations
- Realistic noise patterns
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os


def generate_solar_dataset(
    start_date: str = '2024-01-01',
    n_days: int = 365,
    latitude: float = -6.2,  # Jakarta, Indonesia
    random_seed: int = 42
) -> pd.DataFrame:
    """
    Generate synthetic solar irradiance dataset.
    
    Parameters
    ----------
    start_date : str
        Start date in YYYY-MM-DD format.
    n_days : int
        Number of days to generate.
    latitude : float
        Latitude for sun position calculation.
    random_seed : int
        Random seed for reproducibility.
    
    Returns
    -------
    pd.DataFrame
        Generated solar dataset.
    """
    np.random.seed(random_seed)
    
    # Generate timestamps (hourly)
    start = pd.Timestamp(start_date)
    timestamps = pd.date_range(start=start, periods=n_days * 24, freq='H')
    
    n_hours = len(timestamps)
    
    # Extract time components
    hours = timestamps.hour
    day_of_year = timestamps.dayofyear
    
    # =========================================
    # GENERATE GHI (Global Horizontal Irradiance)
    # =========================================
    
    # Solar declination angle (seasonal variation)
    declination = 23.45 * np.sin(np.radians(360 / 365 * (day_of_year - 81)))
    
    # Hour angle (sun position during day)
    hour_angle = 15 * (hours - 12)  # degrees from solar noon
    
    # Calculate solar elevation
    lat_rad = np.radians(latitude)
    decl_rad = np.radians(declination)
    hour_rad = np.radians(hour_angle)
    
    sin_elevation = (np.sin(lat_rad) * np.sin(decl_rad) + 
                    np.cos(lat_rad) * np.cos(decl_rad) * np.cos(hour_rad))
    solar_elevation = np.degrees(np.arcsin(np.clip(sin_elevation, -1, 1)))
    
    # Clear sky GHI model (simplified)
    clear_sky_ghi = np.maximum(0, 1100 * np.sin(np.radians(np.maximum(0, solar_elevation))))
    
    # Add seasonal variation
    seasonal_factor = 1 + 0.1 * np.sin(np.radians(360 / 365 * (day_of_year - 172)))
    
    # =========================================
    # GENERATE CLOUD COVER
    # =========================================
    
    # Random cloud patterns with temporal persistence
    cloud_base = np.zeros(n_hours)
    for i in range(n_hours):
        if i == 0:
            cloud_base[i] = np.random.uniform(0, 100)
        else:
            # AR(1) process for temporal correlation
            cloud_base[i] = 0.95 * cloud_base[i-1] + np.random.normal(0, 10)
    
    cloud_cover = np.clip(cloud_base, 0, 100)
    
    # Seasonal cloud patterns (more clouds in wet season)
    wet_season_factor = 1 + 0.3 * np.sin(np.radians(360 / 365 * (day_of_year - 60)))
    cloud_cover = np.clip(cloud_cover * wet_season_factor, 0, 100)
    
    # =========================================
    # COMPUTE ACTUAL GHI (with cloud effects)
    # =========================================
    
    # Cloud transmission factor
    cloud_transmission = 1 - 0.7 * (cloud_cover / 100)
    
    # Apply cloud effects to clear sky GHI
    ghi = clear_sky_ghi * seasonal_factor * cloud_transmission
    
    # Add realistic noise
    noise = np.random.normal(0, 20, n_hours)
    ghi = np.maximum(0, ghi + noise)
    
    # Zero out nighttime (when sun is below horizon)
    ghi = np.where(solar_elevation < 0, 0, ghi)
    
    # =========================================
    # GENERATE TEMPERATURE
    # =========================================
    
    # Base temperature with seasonal and daily cycles
    base_temp = 28 + 5 * np.sin(np.radians(360 / 365 * (day_of_year - 105)))
    
    # Daily temperature cycle
    daily_cycle = 5 * np.sin(np.radians(15 * (hours - 6)))
    
    # Solar heating effect
    solar_heating = 0.01 * ghi
    
    # Temperature with noise
    temperature = base_temp + daily_cycle + solar_heating + np.random.normal(0, 1.5, n_hours)
    temperature = np.clip(temperature, 15, 42)
    
    # =========================================
    # GENERATE HUMIDITY
    # =========================================
    
    # Inverse relationship with temperature
    base_humidity = 75 - 0.8 * (temperature - 25)
    
    # Cloud correlation
    humidity = base_humidity + 0.2 * cloud_cover + np.random.normal(0, 5, n_hours)
    humidity = np.clip(humidity, 30, 98)
    
    # =========================================
    # CREATE DATAFRAME
    # =========================================
    
    df = pd.DataFrame({
        'datetime': timestamps,
        'ghi': np.round(ghi, 1),
        'temperature': np.round(temperature, 1),
        'humidity': np.round(humidity, 1),
        'cloud_cover': np.round(cloud_cover, 1)
    })
    
    return df


def main():
    """Generate and save sample dataset."""
    print("=" * 50)
    print("🌞 GENERATING SAMPLE SOLAR DATASET")
    print("=" * 50)
    
    # Generate dataset
    df = generate_solar_dataset(
        start_date='2024-01-01',
        n_days=365,
        latitude=-6.2,  # Jakarta
        random_seed=42
    )
    
    # Create data directory
    os.makedirs('data', exist_ok=True)
    
    # Save to CSV
    output_path = 'data/sample_solar_data.csv'
    df.to_csv(output_path, index=False)
    
    # Print summary
    print(f"\n📊 Dataset Generated:")
    print(f"   • Records: {len(df)}")
    print(f"   • Date Range: {df['datetime'].iloc[0]} to {df['datetime'].iloc[-1]}")
    print(f"   • Columns: {list(df.columns)}")
    print(f"\n📈 GHI Statistics:")
    print(f"   • Mean: {df['ghi'].mean():.1f} W/m²")
    print(f"   • Max: {df['ghi'].max():.1f} W/m²")
    print(f"   • Daytime Mean: {df[df['ghi'] > 0]['ghi'].mean():.1f} W/m²")
    print(f"\n✅ Saved to: {output_path}")
    
    return df


if __name__ == "__main__":
    main()
