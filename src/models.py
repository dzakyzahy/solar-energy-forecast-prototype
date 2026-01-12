"""
Machine Learning Models Module for Solar Energy Forecasting AI
================================================================

This module implements and manages machine learning models for
solar irradiance prediction. It provides:
- Linear Regression (baseline model)
- Random Forest Regressor (ensemble method)
- Gradient Boosting Regressor (sequential ensemble)

Model Selection Rationale:
    - Linear Regression: Simple, interpretable baseline
    - Random Forest: Captures non-linear relationships, robust to outliers
    - Gradient Boosting: High accuracy, sequential error correction

All models use scikit-learn implementations for reliability and consistency.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
import warnings
import time


class SolarForecastingModels:
    """
    Container class for all forecasting models.
    
    This class manages multiple models, handles training, prediction,
    and comparison. It uses a consistent interface for all models.
    
    Attributes
    ----------
    models : Dict[str, Any]
        Dictionary of trained model objects.
    scalers : Dict[str, StandardScaler]
        Dictionary of fitted scalers for each model.
    training_times : Dict[str, float]
        Training time for each model in seconds.
    feature_names : List[str]
        Names of features used for training.
    
    Example
    -------
    >>> models = SolarForecastingModels()
    >>> models.train_all(X_train, y_train)
    >>> predictions = models.predict_all(X_test)
    """
    
    def __init__(self, random_state: int = 42):
        """
        Initialize the models container.
        
        Parameters
        ----------
        random_state : int
            Random seed for reproducibility.
        """
        self.random_state = random_state
        self.models = {}
        self.scalers = {}
        self.training_times = {}
        self.feature_names = None
        
        # Model configurations
        self.model_configs = {
            'linear_regression': {
                'name': 'Linear Regression',
                'model': LinearRegression(),
                'needs_scaling': True,
                'description': 'Simple linear baseline model'
            },
            'random_forest': {
                'name': 'Random Forest',
                'model': RandomForestRegressor(
                    n_estimators=100,
                    max_depth=15,
                    min_samples_split=5,
                    min_samples_leaf=2,
                    n_jobs=-1,
                    random_state=random_state
                ),
                'needs_scaling': False,
                'description': 'Ensemble of decision trees'
            },
            'gradient_boosting': {
                'name': 'Gradient Boosting',
                'model': GradientBoostingRegressor(
                    n_estimators=100,
                    max_depth=5,
                    learning_rate=0.1,
                    min_samples_split=5,
                    min_samples_leaf=2,
                    random_state=random_state
                ),
                'needs_scaling': False,
                'description': 'Sequential ensemble with boosting'
            }
        }
        
        print("🤖 SolarForecastingModels initialized")
        print(f"   → Available models: {list(self.model_configs.keys())}")
    
    def train_model(
        self,
        model_key: str,
        X_train: pd.DataFrame,
        y_train: pd.Series
    ) -> None:
        """
        Train a single model.
        
        Parameters
        ----------
        model_key : str
            Key of the model to train.
        X_train : pd.DataFrame
            Training features.
        y_train : pd.Series
            Training target.
        """
        if model_key not in self.model_configs:
            raise ValueError(f"Unknown model: {model_key}")
        
        config = self.model_configs[model_key]
        print(f"\n🔧 Training {config['name']}...")
        
        # Store feature names
        self.feature_names = list(X_train.columns)
        
        # Apply scaling if needed
        if config['needs_scaling']:
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_train)
            self.scalers[model_key] = scaler
        else:
            X_scaled = X_train.values
            self.scalers[model_key] = None
        
        # Train the model
        start_time = time.time()
        model = config['model']
        model.fit(X_scaled, y_train)
        training_time = time.time() - start_time
        
        # Store results
        self.models[model_key] = model
        self.training_times[model_key] = training_time
        
        print(f"   ✅ Training completed in {training_time:.2f}s")
    
    def train_all(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series
    ) -> Dict[str, float]:
        """
        Train all available models.
        
        Parameters
        ----------
        X_train : pd.DataFrame
            Training features.
        y_train : pd.Series
            Training target.
        
        Returns
        -------
        Dict[str, float]
            Training times for each model.
        """
        print("\n" + "=" * 50)
        print("🎯 TRAINING ALL MODELS")
        print("=" * 50)
        
        for model_key in self.model_configs:
            self.train_model(model_key, X_train, y_train)
        
        print("\n" + "-" * 50)
        print("📊 Training Summary:")
        for key, time_val in self.training_times.items():
            print(f"   • {self.model_configs[key]['name']}: {time_val:.2f}s")
        
        return self.training_times
    
    def predict(
        self,
        model_key: str,
        X: pd.DataFrame
    ) -> np.ndarray:
        """
        Generate predictions using a trained model.
        
        Parameters
        ----------
        model_key : str
            Key of the model to use.
        X : pd.DataFrame
            Features for prediction.
        
        Returns
        -------
        np.ndarray
            Predicted values.
        """
        if model_key not in self.models:
            raise ValueError(f"Model '{model_key}' has not been trained")
        
        # Apply scaling if needed
        if self.scalers[model_key] is not None:
            X_scaled = self.scalers[model_key].transform(X)
        else:
            X_scaled = X.values
        
        # Generate predictions
        predictions = self.models[model_key].predict(X_scaled)
        
        # Ensure non-negative predictions (GHI cannot be negative)
        predictions = np.maximum(predictions, 0)
        
        return predictions
    
    def predict_all(
        self,
        X: pd.DataFrame
    ) -> Dict[str, np.ndarray]:
        """
        Generate predictions using all trained models.
        
        Parameters
        ----------
        X : pd.DataFrame
            Features for prediction.
        
        Returns
        -------
        Dict[str, np.ndarray]
            Predictions from each model.
        """
        predictions = {}
        
        for model_key in self.models:
            predictions[model_key] = self.predict(model_key, X)
        
        return predictions
    
    def get_feature_importance(
        self,
        model_key: str
    ) -> Optional[pd.DataFrame]:
        """
        Get feature importance for tree-based models.
        
        Parameters
        ----------
        model_key : str
            Key of the model.
        
        Returns
        -------
        Optional[pd.DataFrame]
            DataFrame with feature names and importance scores,
            or None for models without feature importance.
        """
        if model_key not in self.models:
            return None
        
        model = self.models[model_key]
        
        # Check if model has feature_importances_
        if not hasattr(model, 'feature_importances_'):
            # For linear regression, use coefficients
            if hasattr(model, 'coef_'):
                importance = np.abs(model.coef_)
            else:
                return None
        else:
            importance = model.feature_importances_
        
        # Create DataFrame
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        # Normalize to percentages
        importance_df['importance_pct'] = (
            importance_df['importance'] / importance_df['importance'].sum() * 100
        )
        
        return importance_df
    
    def get_model_info(self, model_key: str) -> Dict[str, Any]:
        """
        Get information about a specific model.
        
        Parameters
        ----------
        model_key : str
            Key of the model.
        
        Returns
        -------
        Dict[str, Any]
            Model information dictionary.
        """
        if model_key not in self.model_configs:
            return {}
        
        config = self.model_configs[model_key]
        model = self.models.get(model_key)
        
        info = {
            'name': config['name'],
            'description': config['description'],
            'trained': model_key in self.models,
            'training_time': self.training_times.get(model_key, 0),
        }
        
        # Add model-specific parameters
        if model is not None:
            if hasattr(model, 'n_estimators'):
                info['n_estimators'] = model.n_estimators
            if hasattr(model, 'max_depth'):
                info['max_depth'] = model.max_depth
            if hasattr(model, 'learning_rate'):
                info['learning_rate'] = model.learning_rate
        
        return info


def train_linear_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series
) -> Tuple[LinearRegression, StandardScaler]:
    """
    Train a Linear Regression model with scaling.
    
    Standalone function for simple use cases.
    
    Parameters
    ----------
    X_train : pd.DataFrame
        Training features.
    y_train : pd.Series
        Training target.
    
    Returns
    -------
    Tuple[LinearRegression, StandardScaler]
        Trained model and fitted scaler.
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    
    model = LinearRegression()
    model.fit(X_scaled, y_train)
    
    return model, scaler


def train_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_estimators: int = 100,
    max_depth: int = 15,
    random_state: int = 42
) -> RandomForestRegressor:
    """
    Train a Random Forest Regressor.
    
    Parameters
    ----------
    X_train : pd.DataFrame
        Training features.
    y_train : pd.Series
        Training target.
    n_estimators : int
        Number of trees in the forest.
    max_depth : int
        Maximum depth of trees.
    random_state : int
        Random seed for reproducibility.
    
    Returns
    -------
    RandomForestRegressor
        Trained model.
    """
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=5,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=random_state
    )
    
    model.fit(X_train, y_train)
    
    return model


def train_gradient_boosting(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_estimators: int = 100,
    max_depth: int = 5,
    learning_rate: float = 0.1,
    random_state: int = 42
) -> GradientBoostingRegressor:
    """
    Train a Gradient Boosting Regressor.
    
    Parameters
    ----------
    X_train : pd.DataFrame
        Training features.
    y_train : pd.Series
        Training target.
    n_estimators : int
        Number of boosting stages.
    max_depth : int
        Maximum depth of individual trees.
    learning_rate : float
        Learning rate (shrinkage).
    random_state : int
        Random seed for reproducibility.
    
    Returns
    -------
    GradientBoostingRegressor
        Trained model.
    """
    model = GradientBoostingRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=random_state
    )
    
    model.fit(X_train, y_train)
    
    return model


if __name__ == "__main__":
    print("Models Module - Ready")
    print("=" * 50)
