"""
Feature Engineering Module for Solar Energy Forecasting AI
===========================================================

This module transforms raw solar data into features suitable for
machine learning models. It handles:
- Temporal feature extraction (hour, day, month, day of year)
- Cyclical encoding for periodic features
- Lag feature creation for time series patterns
- Feature scaling and normalization

Scientific Rationale:
    Solar irradiance follows strong temporal patterns due to:
    - Daily cycle (sun position)
    - Seasonal variations (Earth's tilt)
    - Weather persistence (autocorrelation)
    
    These patterns are captured through temporal and lag features.
"""

import pandas as pd
import numpy as np
from typing import List, Tuple, Optional
import warnings


def extract_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract temporal features from datetime index.
    
    Features extracted:
    - hour: Hour of day (0-23)
    - day: Day of month (1-31)
    - month: Month of year (1-12)
    - day_of_year: Day of year (1-366)
    - day_of_week: Day of week (0-6, Monday=0)
    - is_weekend: Boolean indicator
    
    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame with datetime index.
    
    Returns
    -------
    pd.DataFrame
        DataFrame with added temporal features.
    
    Example
    -------
    >>> df_features = extract_temporal_features(df)
    >>> print(df_features[['hour', 'month', 'day_of_year']].head())
    """
    print("🕐 Extracting temporal features...")
    
    # Ensure we have a datetime index
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame must have a DatetimeIndex")
    
    # Make a copy to avoid modifying original
    df = df.copy()
    
    # Basic temporal features
    df['hour'] = df.index.hour
    df['day'] = df.index.day
    df['month'] = df.index.month
    df['day_of_year'] = df.index.dayofyear
    df['day_of_week'] = df.index.dayofweek
    
    # Derived features
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    
    # Season encoding (meteorological seasons)
    df['season'] = df['month'].apply(lambda m: get_season(m))
    
    print(f"   → Added 7 temporal features")
    
    return df


def get_season(month: int) -> int:
    """
    Convert month to meteorological season.
    
    Seasons:
    - Winter (Dec, Jan, Feb): 0
    - Spring (Mar, Apr, May): 1
    - Summer (Jun, Jul, Aug): 2
    - Fall (Sep, Oct, Nov): 3
    
    Parameters
    ----------
    month : int
        Month number (1-12).
    
    Returns
    -------
    int
        Season code (0-3).
    """
    if month in [12, 1, 2]:
        return 0  # Winter
    elif month in [3, 4, 5]:
        return 1  # Spring
    elif month in [6, 7, 8]:
        return 2  # Summer
    else:
        return 3  # Fall


def create_cyclical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create cyclical (sin/cos) encodings for periodic features.
    
    Periodic features like hour and month wrap around. Standard encoding
    treats 23:00 and 00:00 as very different, but cyclical encoding
    correctly represents their proximity.
    
    Features created:
    - hour_sin, hour_cos: Hour of day
    - month_sin, month_cos: Month of year
    - day_of_year_sin, day_of_year_cos: Day of year
    
    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame with temporal features.
    
    Returns
    -------
    pd.DataFrame
        DataFrame with added cyclical features.
    """
    print("🔄 Creating cyclical encodings...")
    
    df = df.copy()
    
    # Hour of day (24-hour cycle)
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    
    # Month of year (12-month cycle)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    
    # Day of year (365-day cycle)
    df['day_of_year_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365)
    df['day_of_year_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365)
    
    print(f"   → Added 6 cyclical features")
    
    return df


def create_lag_features(
    df: pd.DataFrame,
    target_col: str = 'ghi',
    lags: List[int] = [1, 2, 3, 24]
) -> pd.DataFrame:
    """
    Create lag features for time series forecasting.
    
    Lag features capture temporal autocorrelation:
    - t-1, t-2, t-3: Short-term persistence (weather doesn't change instantly)
    - t-24: Daily pattern (similar conditions at same hour yesterday)
    
    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame with datetime index.
    target_col : str
        Column to create lags for (default: 'ghi').
    lags : List[int]
        List of lag periods to create (default: [1, 2, 3, 24]).
    
    Returns
    -------
    pd.DataFrame
        DataFrame with added lag features.
    
    Notes
    -----
    Lag features introduce NaN values at the beginning of the series.
    These should be handled before training.
    """
    print(f"⏮️ Creating lag features for {target_col}...")
    
    df = df.copy()
    
    for lag in lags:
        col_name = f'{target_col}_lag_{lag}'
        df[col_name] = df[target_col].shift(lag)
        
    print(f"   → Added {len(lags)} lag features: {lags}")
    
    return df


def create_rolling_features(
    df: pd.DataFrame,
    target_col: str = 'ghi',
    windows: List[int] = [3, 6, 24]
) -> pd.DataFrame:
    """
    Create rolling window statistics as features.
    
    Rolling features capture recent trends and variability:
    - Rolling mean: Average recent conditions
    - Rolling std: Recent variability (cloud fluctuations)
    - Rolling max/min: Recent extremes
    
    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    target_col : str
        Column to compute rolling stats for.
    windows : List[int]
        Window sizes in hours.
    
    Returns
    -------
    pd.DataFrame
        DataFrame with added rolling features.
    """
    print(f"📊 Creating rolling features for {target_col}...")
    
    df = df.copy()
    
    for window in windows:
        # Rolling mean (shifted by 1 to prevent data leakage)
        df[f'{target_col}_rolling_mean_{window}'] = (
            df[target_col].shift(1).rolling(window=window, min_periods=1).mean()
        )
        
        # Rolling std (shifted by 1 to prevent data leakage)
        df[f'{target_col}_rolling_std_{window}'] = (
            df[target_col].shift(1).rolling(window=window, min_periods=1).std().fillna(0)
        )
    
    print(f"   → Added {len(windows) * 2} rolling features")
    
    return df


def create_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create interaction features between variables.
    
    Physical interactions that affect solar output:
    - Temperature × Hour: Thermal effects vary with sun position
    - Cloud cover × GHI: Cloud impact on irradiance
    - Humidity × Temperature: Affects atmospheric clarity
    
    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    
    Returns
    -------
    pd.DataFrame
        DataFrame with interaction features.
    """
    print("🔗 Creating interaction features...")
    
    df = df.copy()
    n_features = 0
    
    # Temperature-hour interaction (if temperature available)
    if 'temperature' in df.columns and 'hour' in df.columns:
        df['temp_hour_interaction'] = df['temperature'] * df['hour_sin']
        n_features += 1
    
    # Clear sky indicator (low humidity, no clouds)
    if 'humidity' in df.columns and 'cloud_cover' in df.columns:
        df['clear_sky_indicator'] = (100 - df['humidity']) * (100 - df['cloud_cover']) / 10000
        n_features += 1
    
    # Daylight indicator (approximate based on hour)
    if 'hour' in df.columns:
        df['is_daylight'] = ((df['hour'] >= 6) & (df['hour'] <= 18)).astype(int)
        n_features += 1
    
    print(f"   → Added {n_features} interaction features")
    
    return df


def engineer_all_features(
    df: pd.DataFrame,
    lags: List[int] = [1, 2, 3, 24],
    rolling_windows: List[int] = [3, 6, 24]
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Apply all feature engineering steps in sequence.
    
    This is the main entry point for feature engineering. It chains
    all individual transformations in the correct order.
    
    Parameters
    ----------
    df : pd.DataFrame
        Raw input DataFrame with datetime index.
    lags : List[int]
        Lag periods for lag features.
    rolling_windows : List[int]
        Window sizes for rolling features.
    
    Returns
    -------
    Tuple[pd.DataFrame, List[str]]
        - Transformed DataFrame with all features
        - List of feature column names (excludes target)
    """
    print("\n" + "=" * 50)
    print("🔧 FEATURE ENGINEERING PIPELINE")
    print("=" * 50 + "\n")
    
    # Store original target for reference
    original_target = df['ghi'].copy()
    
    # Step 1: Temporal features
    df = extract_temporal_features(df)
    
    # Step 2: Cyclical encodings
    df = create_cyclical_features(df)
    
    # Step 3: Lag features
    df = create_lag_features(df, 'ghi', lags)
    
    # Step 4: Rolling features
    df = create_rolling_features(df, 'ghi', rolling_windows)
    
    # Step 5: Interaction features
    df = create_interaction_features(df)
    
    # Handle NaN values created by lag/rolling features
    initial_len = len(df)
    max_lag = max(lags + rolling_windows)
    df = df.iloc[max_lag:]  # Remove rows with NaN from lag features
    
    print(f"\n📉 Removed {initial_len - len(df)} rows due to lag features")
    print(f"✅ Final dataset: {len(df)} rows")
    
    # Identify feature columns (exclude target and original inputs)
    exclude_cols = ['ghi', 'temperature', 'humidity', 'cloud_cover']
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    print(f"\n📋 Total features created: {len(feature_cols)}")
    
    return df, feature_cols


def prepare_train_test_split(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = 'ghi',
    test_size: float = 0.2
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split data into training and testing sets respecting time order.
    
    IMPORTANT: No shuffling is performed to prevent data leakage
    in time series forecasting.
    
    Parameters
    ----------
    df : pd.DataFrame
        Feature-engineered DataFrame.
    feature_cols : List[str]
        List of feature column names.
    target_col : str
        Name of target column.
    test_size : float
        Proportion of data for testing (0-1).
    
    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]
        X_train, X_test, y_train, y_test
    """
    print(f"\n📊 Splitting data (Train: {(1-test_size)*100:.0f}%, Test: {test_size*100:.0f}%)")
    
    # Calculate split index
    split_idx = int(len(df) * (1 - test_size))
    
    # Split maintaining time order (NO SHUFFLING)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]
    
    # Separate features and target
    X_train = train_df[feature_cols]
    X_test = test_df[feature_cols]
    y_train = train_df[target_col]
    y_test = test_df[target_col]
    
    print(f"   → Training set: {len(X_train)} samples ({train_df.index.min()} to {train_df.index.max()})")
    print(f"   → Test set: {len(X_test)} samples ({test_df.index.min()} to {test_df.index.max()})")
    
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    # Example usage demonstration
    print("Feature Engineering Module - Test")
    print("=" * 50)
