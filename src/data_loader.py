"""
Data Loader Module for Solar Energy Forecasting AI
===================================================

This module handles all data loading, validation, and cleaning operations
for solar irradiance datasets. It ensures data quality and provides
warnings for potential issues.

Functions:
    - load_solar_data: Main entry point for loading CSV data
    - validate_columns: Check required columns exist
    - handle_missing_values: Robust missing value imputation
    - detect_data_quality_issues: Identify anomalies and warn users
"""

import pandas as pd
import numpy as np
from typing import Tuple, List, Optional
import warnings


# Required columns for the solar forecasting system
REQUIRED_COLUMNS = ['datetime', 'GHI']
OPTIONAL_COLUMNS = ['temperature', 'humidity', 'cloud_cover']


def load_solar_data(filepath: str, datetime_col: str = 'datetime') -> pd.DataFrame:
    """
    Load solar irradiance data from a CSV file.
    
    This function performs comprehensive data loading, validation,
    and initial cleaning to prepare data for the forecasting pipeline.
    
    Parameters
    ----------
    filepath : str
        Path to the CSV file containing solar data.
    datetime_col : str, optional
        Name of the datetime column (default: 'datetime').
    
    Returns
    -------
    pd.DataFrame
        Cleaned and validated DataFrame with datetime index.
    
    Raises
    ------
    FileNotFoundError
        If the specified file does not exist.
    ValueError
        If required columns are missing.
    
    Example
    -------
    >>> df = load_solar_data('data/solar_data.csv')
    >>> print(df.head())
    """
    print(f"📂 Loading data from: {filepath}")
    
    # Load the CSV file
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        raise FileNotFoundError(f"❌ Data file not found: {filepath}")
    except Exception as e:
        raise ValueError(f"❌ Error reading CSV file: {e}")
    
    print(f"   → Loaded {len(df)} rows, {len(df.columns)} columns")
    
    # Validate required columns
    df = validate_columns(df, datetime_col)
    
    # Parse datetime and set as index
    df = parse_datetime_column(df, datetime_col)
    
    # Handle missing values
    df = handle_missing_values(df)
    
    # Detect quality issues
    detect_data_quality_issues(df)
    
    # Validate units and ranges
    validate_data_ranges(df)
    
    print(f"✅ Data loaded successfully: {len(df)} valid records")
    
    return df


def validate_columns(df: pd.DataFrame, datetime_col: str) -> pd.DataFrame:
    """
    Validate that required columns exist in the dataset.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame to validate.
    datetime_col : str
        Name of the datetime column.
    
    Returns
    -------
    pd.DataFrame
        DataFrame with standardized column names.
    
    Raises
    ------
    ValueError
        If required columns are missing.
    """
    # Standardize column names (lowercase, strip whitespace)
    df.columns = df.columns.str.strip().str.lower()
    
    # Check for datetime column (allow variations)
    datetime_variations = ['datetime', 'date', 'time', 'timestamp', 'date_time']
    datetime_found = False
    
    for var in datetime_variations:
        if var in df.columns:
            df = df.rename(columns={var: 'datetime'})
            datetime_found = True
            break
    
    if not datetime_found:
        raise ValueError(
            f"❌ Datetime column not found. Expected one of: {datetime_variations}"
        )
    
    # Check for GHI column (allow variations)
    ghi_variations = ['ghi', 'irradiance', 'solar_irradiance', 'global_horizontal_irradiance']
    ghi_found = False
    
    for var in ghi_variations:
        if var in df.columns:
            df = df.rename(columns={var: 'ghi'})
            ghi_found = True
            break
    
    if not ghi_found:
        raise ValueError(
            f"❌ GHI column not found. Expected one of: {ghi_variations}"
        )
    
    # Report optional columns found
    optional_found = [col for col in OPTIONAL_COLUMNS if col in df.columns]
    if optional_found:
        print(f"   → Optional columns found: {optional_found}")
    
    return df


def parse_datetime_column(df: pd.DataFrame, datetime_col: str = 'datetime') -> pd.DataFrame:
    """
    Parse the datetime column and set it as the DataFrame index.
    
    Handles multiple datetime formats automatically.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    datetime_col : str
        Name of the datetime column.
    
    Returns
    -------
    pd.DataFrame
        DataFrame with datetime index.
    """
    try:
        df['datetime'] = pd.to_datetime(df['datetime'], infer_datetime_format=True)
        df = df.set_index('datetime')
        df = df.sort_index()  # Ensure chronological order
    except Exception as e:
        raise ValueError(f"❌ Error parsing datetime: {e}")
    
    return df


def handle_missing_values(df: pd.DataFrame, method: str = 'interpolate') -> pd.DataFrame:
    """
    Handle missing values in the dataset using appropriate methods.
    
    Different strategies are applied based on the nature of the variable:
    - GHI: Linear interpolation (preserves temporal patterns)
    - Temperature: Forward fill then backward fill
    - Other: Linear interpolation
    
    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame with potential missing values.
    method : str, optional
        Default imputation method ('interpolate' or 'ffill').
    
    Returns
    -------
    pd.DataFrame
        DataFrame with missing values handled.
    """
    missing_before = df.isnull().sum()
    
    if missing_before.sum() > 0:
        print(f"   → Missing values detected:")
        for col, count in missing_before[missing_before > 0].items():
            pct = (count / len(df)) * 100
            print(f"      • {col}: {count} ({pct:.1f}%)")
    
    # Interpolate GHI (linear for smooth solar curves)
    if 'ghi' in df.columns:
        df['ghi'] = df['ghi'].interpolate(method='linear', limit=6)
        # Handle edge cases
        df['ghi'] = df['ghi'].fillna(0)  # Night time defaults
    
    # Temperature: forward fill then backward fill
    if 'temperature' in df.columns:
        df['temperature'] = df['temperature'].interpolate(method='linear', limit=6)
        df['temperature'] = df['temperature'].ffill().bfill()
    
    # Humidity and cloud cover: same treatment
    for col in ['humidity', 'cloud_cover']:
        if col in df.columns:
            df[col] = df[col].interpolate(method='linear', limit=6)
            df[col] = df[col].ffill().bfill()
    
    missing_after = df.isnull().sum().sum()
    if missing_before.sum() > 0:
        print(f"   → Remaining missing after imputation: {missing_after}")
    
    return df


def detect_data_quality_issues(df: pd.DataFrame) -> List[str]:
    """
    Detect and report data quality issues.
    
    Checks for:
    - Duplicate timestamps
    - Gaps in time series
    - Outliers in GHI
    - Suspicious patterns
    
    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame to check.
    
    Returns
    -------
    List[str]
        List of warning messages.
    """
    issues = []
    
    # Check for duplicate indices
    if df.index.duplicated().any():
        n_dups = df.index.duplicated().sum()
        issues.append(f"⚠️ Found {n_dups} duplicate timestamps")
        warnings.warn(f"Dataset contains {n_dups} duplicate timestamps")
    
    # Check for time gaps (assuming hourly data)
    if len(df) > 1:
        time_diff = pd.Series(df.index).diff()
        expected_freq = time_diff.mode()[0]
        gaps = time_diff[time_diff > expected_freq * 2]
        if len(gaps) > 0:
            issues.append(f"⚠️ Found {len(gaps)} time gaps larger than expected")
    
    # Check for negative GHI (impossible)
    if 'ghi' in df.columns:
        negative_ghi = (df['ghi'] < 0).sum()
        if negative_ghi > 0:
            issues.append(f"⚠️ Found {negative_ghi} negative GHI values (correcting to 0)")
            df.loc[df['ghi'] < 0, 'ghi'] = 0
    
    # Check for unrealistically high GHI (> 1400 W/m²)
    if 'ghi' in df.columns:
        high_ghi = (df['ghi'] > 1400).sum()
        if high_ghi > 0:
            issues.append(f"⚠️ Found {high_ghi} GHI values > 1400 W/m² (unusual)")
    
    # Print issues
    for issue in issues:
        print(f"   {issue}")
    
    return issues


def validate_data_ranges(df: pd.DataFrame) -> None:
    """
    Validate that data values are within physically plausible ranges.
    
    Provides warnings for values outside expected ranges but does not
    modify the data.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame to validate.
    """
    # Expected ranges for each variable
    ranges = {
        'ghi': (0, 1400),           # W/m²
        'temperature': (-50, 60),    # °C
        'humidity': (0, 100),        # %
        'cloud_cover': (0, 100)      # %
    }
    
    for col, (min_val, max_val) in ranges.items():
        if col in df.columns:
            out_of_range = ((df[col] < min_val) | (df[col] > max_val)).sum()
            if out_of_range > 0:
                print(f"   ⚠️ {col}: {out_of_range} values outside expected range [{min_val}, {max_val}]")


def get_data_summary(df: pd.DataFrame) -> dict:
    """
    Generate a summary of the loaded dataset.
    
    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame.
    
    Returns
    -------
    dict
        Dictionary containing data summary statistics.
    """
    summary = {
        'n_records': len(df),
        'date_range': (df.index.min(), df.index.max()),
        'columns': list(df.columns),
        'resolution': pd.Series(df.index).diff().mode()[0] if len(df) > 1 else None,
        'missing_pct': (df.isnull().sum() / len(df) * 100).to_dict(),
        'ghi_stats': df['ghi'].describe().to_dict() if 'ghi' in df.columns else None
    }
    
    return summary


if __name__ == "__main__":
    # Example usage
    print("Data Loader Module - Test Run")
    print("=" * 50)
    # This will be tested with actual data
