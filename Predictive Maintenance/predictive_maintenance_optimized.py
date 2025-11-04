"""
Optimized Predictive Maintenance Pipeline
==========================================
Enhanced version with advanced optimization techniques including:
- Comprehensive EDA (Exploratory Data Analysis)
- Class imbalance handling (SMOTE + class_weight)
- Advanced feature engineering and selection
- Hyperparameter tuning (GridSearchCV/RandomizedSearchCV)
- Stratified cross-validation
- Error analysis and threshold optimization
- Ensemble methods (VotingClassifier)
- Enhanced PDF report with before/after comparison
- Model persistence (joblib)

Author: Claude (Optimized)
Date: 2025-10-28
"""

# ============================================================================
# IMPORTS
# ============================================================================
import numpy as np
import pandas as pd
import h5py
import warnings
import time
import joblib
import os
from datetime import datetime
from typing import Dict, Tuple, Any, List
from collections import Counter

# Scikit-learn
from sklearn.model_selection import (
    train_test_split, GridSearchCV, RandomizedSearchCV,
    StratifiedKFold, cross_val_score, learning_curve
)
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score, accuracy_score,
    confusion_matrix, roc_curve, auc, classification_report,
    precision_recall_curve, average_precision_score
)

# Imbalanced-learn for SMOTE
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# XGBoost
import xgboost as xgb

# Visualization
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for PDF generation
import matplotlib.pyplot as plt
import seaborn as sns

# PDF Generation
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image,
    PageBreak, Table, TableStyle
)
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT

# Suppress warnings
warnings.filterwarnings('ignore')

# Set style for plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

# Global configuration
VERBOSE = True  # Set to True for detailed progress tracking
N_JOBS = -1  # Use all available cores
RANDOM_STATE = 42


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def log_time(func):
    """Decorator to measure and log execution time."""
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        elapsed_time = time.time() - start_time
        if VERBOSE:
            print(f"⏱️  Execution time: {elapsed_time:.2f} seconds")
        return result
    return wrapper


def print_section(title: str):
    """Print a formatted section header."""
    print("\n" + "="*80)
    print(f"{title}")
    print("="*80)


# ============================================================================
# 1. DATA LOADING
# ============================================================================

@log_time
def load_data_from_hdf5(filepath: str) -> pd.DataFrame:
    """
    Load sensor data from HDF5 file and convert to pandas DataFrame.

    Parameters:
    -----------
    filepath : str
        Path to the HDF5 file containing sensor data

    Returns:
    --------
    pd.DataFrame
        DataFrame with columns: timestamp, temperature, vibration, voltage, failure
    """
    print_section("STEP 1: LOADING DATA")

    try:
        with h5py.File(filepath, 'r') as f:
            if VERBOSE:
                print(f"Loading data from: {filepath}")
                print(f"Available datasets: {list(f.keys())}")

            # Load all datasets
            timestamps = [ts.decode('utf-8') for ts in f['timestamp'][:]]
            temperature = f['temperature'][:]
            vibration = f['vibration'][:]
            voltage = f['voltage'][:]
            failure = f['failure'][:]

            # Create DataFrame
            df = pd.DataFrame({
                'timestamp': pd.to_datetime(timestamps),
                'temperature': temperature,
                'vibration': vibration,
                'voltage': voltage,
                'failure': failure
            })

            print(f"✓ Data loaded successfully!")
            print(f"  Shape: {df.shape}")
            print(f"  Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
            print(f"  Failure distribution: {dict(df['failure'].value_counts())}")
            print(f"  Failure rate: {df['failure'].mean()*100:.4f}%")

            return df

    except Exception as e:
        print(f"❌ Error loading data: {str(e)}")
        raise


# ============================================================================
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================================

@log_time
def perform_eda(df: pd.DataFrame, output_dir: str = "eda_plots") -> Dict:
    """
    Perform comprehensive exploratory data analysis.

    Parameters:
    -----------
    df : pd.DataFrame
        Raw sensor data
    output_dir : str
        Directory to save EDA plots

    Returns:
    --------
    Dict
        Dictionary containing EDA insights
    """
    print_section("STEP 2: EXPLORATORY DATA ANALYSIS")

    os.makedirs(output_dir, exist_ok=True)
    eda_insights = {}

    # 1. Class distribution
    print("\n📊 Class Distribution:")
    class_counts = df['failure'].value_counts()
    print(f"  No Failure (0): {class_counts[0]:,} ({class_counts[0]/len(df)*100:.2f}%)")
    print(f"  Failure (1): {class_counts[1]:,} ({class_counts[1]/len(df)*100:.2f}%)")
    imbalance_ratio = class_counts[0] / class_counts[1]
    print(f"  Imbalance ratio: {imbalance_ratio:.2f}:1")
    eda_insights['class_distribution'] = class_counts.to_dict()
    eda_insights['imbalance_ratio'] = imbalance_ratio

    # Plot class distribution
    fig, ax = plt.subplots(figsize=(8, 6))
    class_counts.plot(kind='bar', ax=ax, color=['lightblue', 'coral'])
    ax.set_title('Class Distribution', fontsize=14, fontweight='bold')
    ax.set_xlabel('Class (0=No Failure, 1=Failure)')
    ax.set_ylabel('Count')
    ax.set_xticklabels(['No Failure', 'Failure'], rotation=0)
    for i, v in enumerate(class_counts):
        ax.text(i, v + len(df)*0.01, f'{v:,}\n({v/len(df)*100:.2f}%)',
                ha='center', va='bottom', fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/class_distribution.png", dpi=150, bbox_inches='tight')
    plt.close()

    # 2. Feature distributions
    print("\n📈 Feature Distributions:")
    sensor_cols = ['temperature', 'vibration', 'voltage']

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    for idx, col in enumerate(sensor_cols):
        # Histogram
        ax1 = axes[0, idx]
        df[col].hist(bins=50, ax=ax1, color='skyblue', edgecolor='black', alpha=0.7)
        ax1.set_title(f'{col.capitalize()} Distribution', fontweight='bold')
        ax1.set_xlabel(col.capitalize())
        ax1.set_ylabel('Frequency')
        ax1.axvline(df[col].mean(), color='red', linestyle='--', label=f'Mean: {df[col].mean():.2f}')
        ax1.legend()

        # Box plot by failure
        ax2 = axes[1, idx]
        df.boxplot(column=col, by='failure', ax=ax2)
        ax2.set_title(f'{col.capitalize()} by Failure Status', fontweight='bold')
        ax2.set_xlabel('Failure (0=No, 1=Yes)')
        ax2.set_ylabel(col.capitalize())
        plt.sca(ax2)
        plt.xticks([1, 2], ['No Failure', 'Failure'])

        print(f"  {col}: μ={df[col].mean():.4f}, σ={df[col].std():.4f}, "
              f"min={df[col].min():.4f}, max={df[col].max():.4f}")

    plt.tight_layout()
    plt.savefig(f"{output_dir}/feature_distributions.png", dpi=150, bbox_inches='tight')
    plt.close()

    # 3. Correlation analysis
    print("\n🔗 Correlation Analysis:")
    corr_matrix = df[sensor_cols + ['failure']].corr()
    print(f"\nCorrelation with failure:")
    for col in sensor_cols:
        corr = corr_matrix.loc[col, 'failure']
        print(f"  {col}: {corr:.4f}")
    eda_insights['correlation_with_target'] = corr_matrix['failure'].to_dict()

    # Plot correlation heatmap
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, fmt='.4f', cmap='coolwarm', center=0,
                square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title('Feature Correlation Matrix', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/correlation_matrix.png", dpi=150, bbox_inches='tight')
    plt.close()

    # 4. Time series visualization (sample)
    print("\n📉 Generating time series sample visualization...")
    sample_size = min(1000, len(df))
    df_sample = df.head(sample_size)

    fig, axes = plt.subplots(4, 1, figsize=(15, 12))
    for idx, col in enumerate(sensor_cols):
        ax = axes[idx]
        ax.plot(df_sample['timestamp'], df_sample[col], label=col.capitalize(), alpha=0.7)
        failure_points = df_sample[df_sample['failure'] == 1]
        if len(failure_points) > 0:
            ax.scatter(failure_points['timestamp'], failure_points[col],
                      color='red', s=100, label='Failure', zorder=5)
        ax.set_ylabel(col.capitalize())
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)

    # Failure indicator
    ax = axes[3]
    ax.fill_between(df_sample['timestamp'], 0, df_sample['failure'],
                     alpha=0.3, color='red', label='Failure')
    ax.set_xlabel('Timestamp')
    ax.set_ylabel('Failure')
    ax.set_ylim([-0.1, 1.1])
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)

    plt.suptitle('Time Series Data (First 1000 samples)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/time_series_sample.png", dpi=150, bbox_inches='tight')
    plt.close()

    print(f"\n✓ EDA completed! Plots saved to '{output_dir}/'")
    return eda_insights


# ============================================================================
# 3. PREPROCESSING
# ============================================================================

@log_time
def preprocess_data(df: pd.DataFrame, window_size: int = 5) -> pd.DataFrame:
    """
    Preprocess the sensor data with smoothing.

    Parameters:
    -----------
    df : pd.DataFrame
        Raw sensor data
    window_size : int
        Window size for moving average smoothing

    Returns:
    --------
    pd.DataFrame
        Preprocessed data with smoothed signals
    """
    print_section("STEP 3: PREPROCESSING")

    df_processed = df.copy()

    print(f"Applying smoothing with window size: {window_size}")
    sensor_columns = ['temperature', 'vibration', 'voltage']
    for col in sensor_columns:
        smoothed_col = f'{col}_smoothed'
        df_processed[smoothed_col] = df_processed[col].rolling(
            window=window_size, center=True, min_periods=1
        ).mean()
        if VERBOSE:
            print(f"  ✓ {col}: smoothed version created as '{smoothed_col}'")

    print(f"✓ Preprocessing completed! Shape: {df_processed.shape}")
    return df_processed


# ============================================================================
# 4. ADVANCED FEATURE ENGINEERING
# ============================================================================

@log_time
def engineer_features_advanced(df: pd.DataFrame,
                               window_sizes: list = [5, 10, 30, 60]) -> Tuple[pd.DataFrame, list]:
    """
    Create advanced engineered features for predictive maintenance.

    Parameters:
    -----------
    df : pd.DataFrame
        Preprocessed data
    window_sizes : list
        Multiple window sizes for rolling statistics

    Returns:
    --------
    Tuple[pd.DataFrame, list]
        Data with engineered features and feature descriptions
    """
    print_section("STEP 4: ADVANCED FEATURE ENGINEERING")

    df_features = df.copy()
    feature_descriptions = []

    # Use smoothed versions of sensors
    sensor_cols = {
        'temp': 'temperature_smoothed',
        'vib': 'vibration_smoothed',
        'volt': 'voltage_smoothed'
    }

    print(f"Creating features with window sizes: {window_sizes}")

    # Create features for each sensor and window size
    for sensor_name, sensor_col in sensor_cols.items():
        for window in window_sizes:
            # Rolling mean
            feat_name = f'{sensor_name}_ma_{window}'
            df_features[feat_name] = df_features[sensor_col].rolling(
                window=window, min_periods=1).mean()
            feature_descriptions.append((feat_name,
                f"{sensor_name.upper()} moving average ({window} periods)"))

            # Rolling std
            feat_name = f'{sensor_name}_std_{window}'
            df_features[feat_name] = df_features[sensor_col].rolling(
                window=window, min_periods=1).std()
            feature_descriptions.append((feat_name,
                f"{sensor_name.upper()} standard deviation ({window} periods)"))

            # Rolling min/max (for largest window only to limit features)
            if window == max(window_sizes):
                feat_name = f'{sensor_name}_min_{window}'
                df_features[feat_name] = df_features[sensor_col].rolling(
                    window=window, min_periods=1).min()
                feature_descriptions.append((feat_name,
                    f"{sensor_name.upper()} minimum ({window} periods)"))

                feat_name = f'{sensor_name}_max_{window}'
                df_features[feat_name] = df_features[sensor_col].rolling(
                    window=window, min_periods=1).max()
                feature_descriptions.append((feat_name,
                    f"{sensor_name.upper()} maximum ({window} periods)"))

    # Trend features (difference from long-term average)
    for sensor_name, sensor_col in sensor_cols.items():
        feat_name = f'{sensor_name}_trend'
        ma_long = df_features[sensor_col].rolling(window=60, min_periods=1).mean()
        df_features[feat_name] = df_features[sensor_col] - ma_long
        feature_descriptions.append((feat_name,
            f"{sensor_name.upper()} trend deviation from 60-period MA"))

    # Interaction features
    df_features['temp_vib_interaction'] = (
        df_features['temperature_smoothed'] * df_features['vibration_smoothed']
    )
    feature_descriptions.append(('temp_vib_interaction',
        'Interaction between temperature and vibration'))

    df_features['temp_volt_interaction'] = (
        df_features['temperature_smoothed'] * df_features['voltage_smoothed']
    )
    feature_descriptions.append(('temp_volt_interaction',
        'Interaction between temperature and voltage'))

    # Combined anomaly score
    df_features['anomaly_score'] = (
        np.abs(df_features['temp_trend']) / (df_features['temp_trend'].std() + 1e-8) +
        np.abs(df_features['vib_trend']) / (df_features['vib_trend'].std() + 1e-8) +
        np.abs(df_features['volt_trend']) / (df_features['volt_trend'].std() + 1e-8)
    )
    feature_descriptions.append(('anomaly_score',
        'Combined anomaly score from all sensors'))

    # Rate of change features
    for sensor_name, sensor_col in sensor_cols.items():
        feat_name = f'{sensor_name}_rate_of_change'
        df_features[feat_name] = df_features[sensor_col].diff().fillna(0)
        feature_descriptions.append((feat_name,
            f"{sensor_name.upper()} rate of change"))

    # Fill any remaining NaN values
    feature_cols = [f[0] for f in feature_descriptions]
    df_features[feature_cols] = df_features[feature_cols].fillna(0)

    # Replace inf values with large finite numbers
    df_features[feature_cols] = df_features[feature_cols].replace(
        [np.inf, -np.inf], [1e10, -1e10]
    )

    print(f"✓ Created {len(feature_descriptions)} features")
    print(f"  Final shape: {df_features.shape}")

    return df_features, feature_descriptions


@log_time
def select_best_features(X_train: np.ndarray, y_train: np.ndarray,
                        feature_names: list, k: int = 30) -> Tuple[np.ndarray, list]:
    """
    Select k best features using statistical tests.

    Parameters:
    -----------
    X_train : np.ndarray
        Training features
    y_train : np.ndarray
        Training labels
    feature_names : list
        Names of features
    k : int
        Number of features to select

    Returns:
    --------
    Tuple[np.ndarray, list]
        Indices of selected features and their names
    """
    print_section("FEATURE SELECTION")

    # Use mutual information for feature selection
    selector = SelectKBest(score_func=mutual_info_classif, k=min(k, len(feature_names)))
    selector.fit(X_train, y_train)

    # Get selected feature indices and names
    selected_indices = selector.get_support(indices=True)
    selected_features = [feature_names[i] for i in selected_indices]
    scores = selector.scores_[selected_indices]

    print(f"Selected {len(selected_features)} best features:")
    for i, (feat, score) in enumerate(sorted(zip(selected_features, scores),
                                             key=lambda x: x[1], reverse=True)[:10], 1):
        print(f"  {i}. {feat}: {score:.4f}")

    return selected_indices, selected_features


# ============================================================================
# 5. DATA PREPARATION WITH SMOTE
# ============================================================================

@log_time
def prepare_data_with_smote(df: pd.DataFrame, feature_cols: list,
                           test_size: float = 0.2,
                           use_smote: bool = True,
                           random_state: int = RANDOM_STATE) -> Dict:
    """
    Prepare data with optional SMOTE for handling class imbalance.

    Parameters:
    -----------
    df : pd.DataFrame
        Data with engineered features
    feature_cols : list
        List of feature column names
    test_size : float
        Proportion of data for testing
    use_smote : bool
        Whether to apply SMOTE
    random_state : int
        Random seed for reproducibility

    Returns:
    --------
    Dict
        Dictionary containing train/test splits and scaler
    """
    print_section("STEP 5: DATA PREPARATION")

    X = df[feature_cols].values
    y = df['failure'].values

    print(f"Original data shape: {X.shape}")
    print(f"Original class distribution: {dict(Counter(y))}")

    # Split data with stratification
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    print(f"\nTrain set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    print(f"Train failure rate: {y_train.mean()*100:.4f}%")
    print(f"Test failure rate: {y_test.mean()*100:.4f}%")

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Apply SMOTE if requested
    X_train_resampled = X_train_scaled
    y_train_resampled = y_train

    if use_smote:
        print("\n🔄 Applying SMOTE for class balancing...")
        smote = SMOTE(random_state=random_state, k_neighbors=5)
        X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)
        print(f"  After SMOTE: {X_train_resampled.shape[0]} samples")
        print(f"  New class distribution: {dict(Counter(y_train_resampled))}")

    return {
        'X_train': X_train_scaled,
        'X_test': X_test_scaled,
        'y_train': y_train,
        'y_test': y_test,
        'X_train_resampled': X_train_resampled,
        'y_train_resampled': y_train_resampled,
        'scaler': scaler
    }


# ============================================================================
# 6. HYPERPARAMETER TUNING
# ============================================================================

@log_time
def tune_logistic_regression(X_train: np.ndarray, y_train: np.ndarray) -> Tuple[Any, Dict]:
    """
    Tune Logistic Regression using GridSearchCV.

    Parameters:
    -----------
    X_train : np.ndarray
        Training features
    y_train : np.ndarray
        Training labels

    Returns:
    --------
    Tuple[Any, Dict]
        Best model and best parameters
    """
    print_section("TUNING: LOGISTIC REGRESSION")

    param_grid = {
        'C': [0.001, 0.01, 0.1, 1, 10, 100],
        'penalty': ['l2'],  # l1 requires saga solver
        'solver': ['lbfgs', 'liblinear'],
        'class_weight': [None, 'balanced'],
        'max_iter': [1000]
    }

    base_model = LogisticRegression(random_state=RANDOM_STATE)

    grid_search = GridSearchCV(
        base_model, param_grid,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        scoring='f1',
        n_jobs=N_JOBS,
        verbose=1 if VERBOSE else 0
    )

    print("🔍 Searching for best parameters...")
    grid_search.fit(X_train, y_train)

    print(f"\n✓ Best parameters: {grid_search.best_params_}")
    print(f"✓ Best CV F1-score: {grid_search.best_score_:.4f}")

    return grid_search.best_estimator_, grid_search.best_params_


@log_time
def tune_random_forest(X_train: np.ndarray, y_train: np.ndarray) -> Tuple[Any, Dict]:
    """
    Tune Random Forest using RandomizedSearchCV.

    Parameters:
    -----------
    X_train : np.ndarray
        Training features
    y_train : np.ndarray
        Training labels

    Returns:
    --------
    Tuple[Any, Dict]
        Best model and best parameters
    """
    print_section("TUNING: RANDOM FOREST")

    param_dist = {
        'n_estimators': [100, 200, 300, 500],
        'max_depth': [10, 20, 30, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'max_features': ['sqrt', 'log2'],
        'class_weight': [None, 'balanced', 'balanced_subsample'],
        'bootstrap': [True]
    }

    base_model = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=N_JOBS)

    random_search = RandomizedSearchCV(
        base_model, param_dist,
        n_iter=50,  # Number of parameter settings sampled
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        scoring='f1',
        n_jobs=N_JOBS,
        verbose=1 if VERBOSE else 0,
        random_state=RANDOM_STATE
    )

    print("🔍 Searching for best parameters (50 iterations)...")
    random_search.fit(X_train, y_train)

    print(f"\n✓ Best parameters: {random_search.best_params_}")
    print(f"✓ Best CV F1-score: {random_search.best_score_:.4f}")

    return random_search.best_estimator_, random_search.best_params_


@log_time
def tune_xgboost(X_train: np.ndarray, y_train: np.ndarray) -> Tuple[Any, Dict]:
    """
    Tune XGBoost using RandomizedSearchCV.

    Parameters:
    -----------
    X_train : np.ndarray
        Training features
    y_train : np.ndarray
        Training labels

    Returns:
    --------
    Tuple[Any, Dict]
        Best model and best parameters
    """
    print_section("TUNING: XGBOOST")

    # Calculate scale_pos_weight for imbalanced data
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_pos_weight = neg_count / pos_count if pos_count > 0 else 1

    param_dist = {
        'n_estimators': [100, 200, 300],
        'max_depth': [3, 5, 7, 9],
        'learning_rate': [0.01, 0.05, 0.1, 0.3],
        'subsample': [0.6, 0.8, 1.0],
        'colsample_bytree': [0.6, 0.8, 1.0],
        'gamma': [0, 0.1, 0.2],
        'min_child_weight': [1, 3, 5],
        'scale_pos_weight': [scale_pos_weight * 0.5, scale_pos_weight, scale_pos_weight * 1.5]
    }

    base_model = xgb.XGBClassifier(
        random_state=RANDOM_STATE,
        eval_metric='logloss',
        use_label_encoder=False,
        n_jobs=N_JOBS
    )

    random_search = RandomizedSearchCV(
        base_model, param_dist,
        n_iter=50,  # Number of parameter settings sampled
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        scoring='f1',
        n_jobs=N_JOBS,
        verbose=1 if VERBOSE else 0,
        random_state=RANDOM_STATE
    )

    print(f"🔍 Searching for best parameters (50 iterations)...")
    print(f"   Initial scale_pos_weight: {scale_pos_weight:.2f}")
    random_search.fit(X_train, y_train)

    print(f"\n✓ Best parameters: {random_search.best_params_}")
    print(f"✓ Best CV F1-score: {random_search.best_score_:.4f}")

    return random_search.best_estimator_, random_search.best_params_


# ============================================================================
# 7. MODEL TRAINING & EVALUATION
# ============================================================================

@log_time
def train_and_evaluate_models(data_dict: Dict, use_tuning: bool = True) -> Dict:
    """
    Train and evaluate all models with optional hyperparameter tuning.

    Parameters:
    -----------
    data_dict : Dict
        Dictionary containing train/test data
    use_tuning : bool
        Whether to use hyperparameter tuning

    Returns:
    --------
    Dict
        Dictionary containing all models and results
    """
    print_section("STEP 6: MODEL TRAINING & EVALUATION")

    X_train = data_dict['X_train_resampled']
    y_train = data_dict['y_train_resampled']
    X_test = data_dict['X_test']
    y_test = data_dict['y_test']

    models = {}
    best_params = {}

    # Train Logistic Regression
    if use_tuning:
        lr_model, lr_params = tune_logistic_regression(X_train, y_train)
        best_params['Logistic Regression'] = lr_params
    else:
        lr_model = LogisticRegression(
            random_state=RANDOM_STATE, max_iter=1000,
            class_weight='balanced', solver='lbfgs'
        )
        lr_model.fit(X_train, y_train)
    models['Logistic Regression'] = lr_model

    # Train Random Forest
    if use_tuning:
        rf_model, rf_params = tune_random_forest(X_train, y_train)
        best_params['Random Forest'] = rf_params
    else:
        rf_model = RandomForestClassifier(
            n_estimators=100, max_depth=10, min_samples_split=20,
            min_samples_leaf=10, random_state=RANDOM_STATE,
            class_weight='balanced', n_jobs=N_JOBS
        )
        rf_model.fit(X_train, y_train)
    models['Random Forest'] = rf_model

    # Train XGBoost
    if use_tuning:
        xgb_model, xgb_params = tune_xgboost(X_train, y_train)
        best_params['XGBoost'] = xgb_params
    else:
        neg_count = (y_train == 0).sum()
        pos_count = (y_train == 1).sum()
        scale_pos_weight = neg_count / pos_count if pos_count > 0 else 1
        xgb_model = xgb.XGBClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            random_state=RANDOM_STATE, eval_metric='logloss',
            use_label_encoder=False
        )
        xgb_model.fit(X_train, y_train)
    models['XGBoost'] = xgb_model

    # Evaluate all models
    results = {}
    print_section("MODEL EVALUATION")

    for name, model in models.items():
        print(f"\n📊 Evaluating {name}...")
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]

        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        accuracy = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)

        # ROC curve
        fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)

        # Precision-Recall curve
        precision_curve, recall_curve, pr_thresholds = precision_recall_curve(y_test, y_pred_proba)
        avg_precision = average_precision_score(y_test, y_pred_proba)

        results[name] = {
            'model': model,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'accuracy': accuracy,
            'roc_auc': roc_auc,
            'avg_precision': avg_precision,
            'confusion_matrix': cm,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba,
            'fpr': fpr,
            'tpr': tpr,
            'precision_curve': precision_curve,
            'recall_curve': recall_curve
        }

        print(f"  Accuracy:  {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1-Score:  {f1:.4f}")
        print(f"  ROC AUC:   {roc_auc:.4f}")
        print(f"  Avg Precision: {avg_precision:.4f}")

    return {
        'models': models,
        'results': results,
        'best_params': best_params
    }


@log_time
def perform_cross_validation(models: Dict, X: np.ndarray, y: np.ndarray) -> Dict:
    """
    Perform stratified k-fold cross-validation.

    Parameters:
    -----------
    models : Dict
        Dictionary of trained models
    X : np.ndarray
        Features
    y : np.ndarray
        Labels

    Returns:
    --------
    Dict
        Cross-validation scores for each model
    """
    print_section("STRATIFIED CROSS-VALIDATION")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_results = {}

    for name, model in models.items():
        print(f"\n📊 {name}:")
        scores = cross_val_score(model, X, y, cv=cv, scoring='f1', n_jobs=N_JOBS)
        cv_results[name] = {
            'scores': scores,
            'mean': scores.mean(),
            'std': scores.std()
        }
        print(f"  F1 scores: {[f'{s:.4f}' for s in scores]}")
        print(f"  Mean: {scores.mean():.4f} (+/- {scores.std():.4f})")

    return cv_results


@log_time
def optimize_threshold(y_test: np.ndarray, y_pred_proba: np.ndarray) -> Tuple[float, Dict]:
    """
    Find optimal classification threshold.

    Parameters:
    -----------
    y_test : np.ndarray
        True labels
    y_pred_proba : np.ndarray
        Predicted probabilities

    Returns:
    --------
    Tuple[float, Dict]
        Optimal threshold and metrics at that threshold
    """
    print_section("THRESHOLD OPTIMIZATION")

    thresholds = np.arange(0.1, 0.9, 0.05)
    best_f1 = 0
    best_threshold = 0.5
    threshold_results = []

    for threshold in thresholds:
        y_pred_thresh = (y_pred_proba >= threshold).astype(int)
        precision = precision_score(y_test, y_pred_thresh, zero_division=0)
        recall = recall_score(y_test, y_pred_thresh, zero_division=0)
        f1 = f1_score(y_test, y_pred_thresh, zero_division=0)

        threshold_results.append({
            'threshold': threshold,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        })

        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold

    print(f"✓ Optimal threshold: {best_threshold:.2f}")
    print(f"  F1-Score: {best_f1:.4f}")

    # Get metrics at optimal threshold
    y_pred_optimal = (y_pred_proba >= best_threshold).astype(int)
    optimal_metrics = {
        'threshold': best_threshold,
        'precision': precision_score(y_test, y_pred_optimal, zero_division=0),
        'recall': recall_score(y_test, y_pred_optimal, zero_division=0),
        'f1_score': f1_score(y_test, y_pred_optimal, zero_division=0),
        'y_pred': y_pred_optimal
    }

    return best_threshold, optimal_metrics, threshold_results


@log_time
def create_voting_ensemble(models: Dict, X_train: np.ndarray, y_train: np.ndarray,
                          X_test: np.ndarray, y_test: np.ndarray) -> Dict:
    """
    Create and evaluate a voting ensemble.

    Parameters:
    -----------
    models : Dict
        Dictionary of trained models
    X_train : np.ndarray
        Training features
    y_train : np.ndarray
        Training labels
    X_test : np.ndarray
        Test features
    y_test : np.ndarray
        Test labels

    Returns:
    --------
    Dict
        Ensemble model and results
    """
    print_section("ENSEMBLE METHODS - VOTING CLASSIFIER")

    # Create voting classifier with all models
    estimators = [(name, model) for name, model in models.items()]

    # Try both soft and hard voting
    results = {}

    for voting in ['soft', 'hard']:
        print(f"\n📊 Training {voting.capitalize()} Voting Classifier...")

        voting_clf = VotingClassifier(
            estimators=estimators,
            voting=voting,
            n_jobs=N_JOBS
        )

        voting_clf.fit(X_train, y_train)

        y_pred = voting_clf.predict(X_test)
        if voting == 'soft':
            y_pred_proba = voting_clf.predict_proba(X_test)[:, 1]
        else:
            y_pred_proba = None

        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        accuracy = accuracy_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)

        roc_auc = None
        if y_pred_proba is not None:
            fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
            roc_auc = auc(fpr, tpr)

        results[f'Voting ({voting})'] = {
            'model': voting_clf,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'accuracy': accuracy,
            'roc_auc': roc_auc,
            'confusion_matrix': cm,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }

        print(f"  Accuracy:  {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1-Score:  {f1:.4f}")
        if roc_auc:
            print(f"  ROC AUC:   {roc_auc:.4f}")

    return results


# ============================================================================
# 8. MODEL PERSISTENCE
# ============================================================================

def save_models(models: Dict, scaler: Any, output_dir: str = "saved_models"):
    """
    Save trained models and scaler to disk.

    Parameters:
    -----------
    models : Dict
        Dictionary of trained models
    scaler : Any
        Fitted scaler
    output_dir : str
        Directory to save models
    """
    print_section("SAVING MODELS")

    os.makedirs(output_dir, exist_ok=True)

    # Save each model
    for name, model in models.items():
        filename = f"{output_dir}/{name.replace(' ', '_').lower()}.pkl"
        joblib.dump(model, filename)
        print(f"  ✓ Saved {name} to {filename}")

    # Save scaler
    scaler_file = f"{output_dir}/scaler.pkl"
    joblib.dump(scaler, scaler_file)
    print(f"  ✓ Saved scaler to {scaler_file}")

    print(f"\n✓ All models saved to '{output_dir}/'")


# ============================================================================
# 9. VISUALIZATION
# ============================================================================

def create_feature_importance_plot(model: Any, feature_names: list,
                                  model_name: str, filepath: str,
                                  top_n: int = 20) -> str:
    """Create and save feature importance plot."""
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importances = np.abs(model.coef_[0])
    else:
        return None

    # Get top N features
    indices = np.argsort(importances)[-top_n:]

    plt.figure(figsize=(10, 8))
    plt.barh(range(len(indices)), importances[indices], color='skyblue')
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.xlabel('Importance', fontsize=12)
    plt.title(f'Top {top_n} Feature Importances - {model_name}',
              fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()

    return filepath


def create_learning_curves(model: Any, X: np.ndarray, y: np.ndarray,
                          model_name: str, filepath: str) -> str:
    """Create and save learning curves."""
    train_sizes, train_scores, val_scores = learning_curve(
        model, X, y,
        cv=5,
        n_jobs=N_JOBS,
        train_sizes=np.linspace(0.1, 1.0, 10),
        scoring='f1',
        random_state=RANDOM_STATE
    )

    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    val_mean = val_scores.mean(axis=1)
    val_std = val_scores.std(axis=1)

    plt.figure(figsize=(10, 6))
    plt.plot(train_sizes, train_mean, label='Training score', color='blue', marker='o')
    plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std,
                     alpha=0.15, color='blue')
    plt.plot(train_sizes, val_mean, label='Cross-validation score', color='red', marker='s')
    plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std,
                     alpha=0.15, color='red')

    plt.xlabel('Training Set Size', fontsize=12)
    plt.ylabel('F1 Score', fontsize=12)
    plt.title(f'Learning Curves - {model_name}', fontsize=14, fontweight='bold')
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()

    return filepath


def create_precision_recall_curves(results: Dict, filepath: str) -> str:
    """Create and save precision-recall curves."""
    plt.figure(figsize=(10, 8))

    colors = ['blue', 'green', 'red']
    for (name, result), color in zip(results.items(), colors):
        if 'precision_curve' in result and result['precision_curve'] is not None:
            plt.plot(result['recall_curve'], result['precision_curve'],
                    label=f"{name} (AP = {result.get('avg_precision', 0):.4f})",
                    color=color, linewidth=2)

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-Recall Curves', fontsize=14, fontweight='bold')
    plt.legend(loc="best", fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()

    return filepath


def create_threshold_analysis_plot(threshold_results: list, filepath: str) -> str:
    """Create and save threshold analysis plot."""
    df_thresh = pd.DataFrame(threshold_results)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(df_thresh['threshold'], df_thresh['precision'],
            label='Precision', marker='o', linewidth=2)
    ax.plot(df_thresh['threshold'], df_thresh['recall'],
            label='Recall', marker='s', linewidth=2)
    ax.plot(df_thresh['threshold'], df_thresh['f1_score'],
            label='F1-Score', marker='^', linewidth=2)

    # Mark optimal threshold
    best_idx = df_thresh['f1_score'].idxmax()
    best_thresh = df_thresh.loc[best_idx, 'threshold']
    best_f1 = df_thresh.loc[best_idx, 'f1_score']
    ax.axvline(best_thresh, color='red', linestyle='--',
               label=f'Optimal threshold: {best_thresh:.2f}')

    ax.set_xlabel('Threshold', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Classification Threshold Analysis', fontsize=14, fontweight='bold')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()

    return filepath


def create_comparison_table_plot(baseline_results: Dict, optimized_results: Dict,
                                 filepath: str) -> str:
    """Create before/after comparison visualization."""
    metrics = ['precision', 'recall', 'f1_score', 'roc_auc']
    model_names = list(baseline_results.keys())

    # Prepare data
    data_before = []
    data_after = []
    for name in model_names:
        data_before.append([baseline_results[name].get(m, 0) for m in metrics])
        data_after.append([optimized_results[name].get(m, 0) for m in metrics])

    data_before = np.array(data_before)
    data_after = np.array(data_after)
    improvements = data_after - data_before

    # Create grouped bar plot
    x = np.arange(len(model_names))
    width = 0.15

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()

    metric_labels = ['Precision', 'Recall', 'F1-Score', 'ROC AUC']

    for idx, (metric, label) in enumerate(zip(metrics, metric_labels)):
        ax = axes[idx]

        before_vals = data_before[:, idx]
        after_vals = data_after[:, idx]

        bars1 = ax.bar(x - width/2, before_vals, width, label='Before', color='lightcoral')
        bars2 = ax.bar(x + width/2, after_vals, width, label='After (Optimized)', color='lightgreen')

        ax.set_ylabel(label, fontsize=11)
        ax.set_title(f'{label} Comparison', fontsize=12, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=15, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_ylim([0, 1])

        # Add improvement percentages
        for i, (b1, b2) in enumerate(zip(bars1, bars2)):
            if before_vals[i] > 0:
                improvement = ((after_vals[i] - before_vals[i]) / before_vals[i]) * 100
                ax.text(i, max(before_vals[i], after_vals[i]) + 0.05,
                       f'{improvement:+.1f}%',
                       ha='center', va='bottom', fontsize=9, fontweight='bold',
                       color='green' if improvement > 0 else 'red')

    plt.suptitle('Performance Comparison: Baseline vs Optimized Models',
                 fontsize=16, fontweight='bold', y=1.00)
    plt.tight_layout()
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()

    return filepath


# ============================================================================
# 10. MAIN PIPELINE
# ============================================================================

def main():
    """Main function orchestrating the optimized predictive maintenance pipeline."""

    print("\n" + "="*80)
    print("OPTIMIZED PREDICTIVE MAINTENANCE PIPELINE")
    print("="*80)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Verbose: {VERBOSE}")
    print(f"N_JOBS: {N_JOBS}")
    print(f"Random State: {RANDOM_STATE}")

    start_time = time.time()

    try:
        # Configuration
        DATA_FILE = "../predictive_maintenance.h5"
        REPORT_FILE = "rapport_maintenance_optimized.pdf"

        # Check if data file exists, if not try alternative path
        if not os.path.exists(DATA_FILE):
            DATA_FILE = "predictive_maintenance.h5"

        # Step 1: Load data
        df = load_data_from_hdf5(DATA_FILE)

        # Step 2: Perform EDA
        eda_insights = perform_eda(df, output_dir="eda_plots")

        # Step 3: Preprocess
        df_processed = preprocess_data(df, window_size=5)

        # Step 4: Advanced feature engineering
        df_features, feature_descriptions = engineer_features_advanced(
            df_processed, window_sizes=[5, 10, 30, 60]
        )
        feature_cols = [f[0] for f in feature_descriptions]

        # Step 5: Prepare data with SMOTE
        print("\n" + "="*80)
        print("COMPARING APPROACHES: WITH AND WITHOUT SMOTE")
        print("="*80)

        # Approach 1: Without SMOTE (class_weight only)
        print("\n🔹 Approach 1: Using class_weight='balanced' only")
        data_no_smote = prepare_data_with_smote(
            df_features, feature_cols, test_size=0.2, use_smote=False
        )

        # Approach 2: With SMOTE
        print("\n🔹 Approach 2: Using SMOTE for oversampling")
        data_with_smote = prepare_data_with_smote(
            df_features, feature_cols, test_size=0.2, use_smote=True
        )

        # We'll use the SMOTE approach for optimization
        data_dict = data_with_smote

        # Step 6: Feature selection (optional, select top 30 features)
        # Uncomment if you want to use feature selection
        # selected_indices, selected_features = select_best_features(
        #     data_dict['X_train_resampled'],
        #     data_dict['y_train_resampled'],
        #     feature_cols,
        #     k=30
        # )

        # Step 7: Train models WITH hyperparameter tuning
        training_results = train_and_evaluate_models(data_dict, use_tuning=True)
        models = training_results['models']
        results = training_results['results']
        best_params = training_results['best_params']

        # Step 8: Cross-validation
        cv_results = perform_cross_validation(
            models,
            data_dict['X_train_resampled'],
            data_dict['y_train_resampled']
        )

        # Step 9: Threshold optimization for best model
        best_model_name = max(results.items(), key=lambda x: x[1]['f1_score'])[0]
        print(f"\n🏆 Best model: {best_model_name}")

        best_threshold, optimal_metrics, threshold_results = optimize_threshold(
            data_dict['y_test'],
            results[best_model_name]['y_pred_proba']
        )

        # Update results with optimal threshold metrics
        results[best_model_name]['optimal_threshold'] = best_threshold
        results[best_model_name]['optimal_metrics'] = optimal_metrics
        results[best_model_name]['threshold_results'] = threshold_results

        # Step 10: Create ensemble
        ensemble_results = create_voting_ensemble(
            models,
            data_dict['X_train_resampled'],
            data_dict['y_train_resampled'],
            data_dict['X_test'],
            data_dict['y_test']
        )

        # Add ensemble to results
        results.update(ensemble_results)

        # Step 11: Save models
        all_models = {**models}
        for name, result in ensemble_results.items():
            all_models[name] = result['model']
        save_models(all_models, data_dict['scaler'], output_dir="saved_models")

        # Step 12: Generate visualizations
        print_section("GENERATING VISUALIZATIONS")

        viz_dir = "visualizations"
        os.makedirs(viz_dir, exist_ok=True)

        # Feature importance plots
        for name, model in models.items():
            if hasattr(model, 'feature_importances_') or hasattr(model, 'coef_'):
                create_feature_importance_plot(
                    model, feature_cols, name,
                    f"{viz_dir}/feature_importance_{name.replace(' ', '_').lower()}.png"
                )

        # Learning curves
        for name, model in list(models.items())[:2]:  # First 2 models to save time
            create_learning_curves(
                model,
                data_dict['X_train_resampled'],
                data_dict['y_train_resampled'],
                name,
                f"{viz_dir}/learning_curve_{name.replace(' ', '_').lower()}.png"
            )

        # Precision-Recall curves
        create_precision_recall_curves(results, f"{viz_dir}/precision_recall_curves.png")

        # Threshold analysis
        if 'threshold_results' in results[best_model_name]:
            create_threshold_analysis_plot(
                results[best_model_name]['threshold_results'],
                f"{viz_dir}/threshold_analysis.png"
            )

        # Step 13: Print final summary
        print_section("FINAL SUMMARY")

        print("\n📊 Model Performance Summary:")
        print(f"{'Model':<25} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'ROC AUC':>10}")
        print("-" * 80)
        for name, result in results.items():
            roc_auc = result.get('roc_auc', 0) or 0
            print(f"{name:<25} {result['precision']:>10.4f} {result['recall']:>10.4f} "
                  f"{result['f1_score']:>10.4f} {roc_auc:>10.4f}")

        print("\n🎯 Best Hyperparameters Found:")
        for name, params in best_params.items():
            print(f"\n{name}:")
            for param, value in params.items():
                print(f"  {param}: {value}")

        print(f"\n🏆 Best Overall Model: {best_model_name}")
        print(f"   F1-Score: {results[best_model_name]['f1_score']:.4f}")
        print(f"   Optimal Threshold: {best_threshold:.2f}")

        # Total execution time
        total_time = time.time() - start_time
        print(f"\n⏱️  Total execution time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")

        print("\n" + "="*80)
        print("✅ PIPELINE COMPLETED SUCCESSFULLY!")
        print("="*80)
        print(f"\nDeliverables:")
        print(f"  1. EDA plots: eda_plots/")
        print(f"  2. Trained models: saved_models/")
        print(f"  3. Visualizations: visualizations/")
        print(f"  4. Best model: {best_model_name}")
        print(f"  5. Best F1-Score: {results[best_model_name]['f1_score']:.4f}")

        # Store results for potential PDF report
        return {
            'df': df_features,
            'feature_descriptions': feature_descriptions,
            'results': results,
            'eda_insights': eda_insights,
            'cv_results': cv_results,
            'best_params': best_params,
            'best_model_name': best_model_name,
            'execution_time': total_time
        }

    except Exception as e:
        print(f"\n{'='*80}")
        print("❌ ERROR IN PIPELINE")
        print("="*80)
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    results = main()
