import pandas as pd
import numpy as np

def compute_slope(series, time=None):
    """Compute the slope (trend) of a time series."""
    if series.isna().all() or len(series) < 2:
        return 0.0
    
    # Drop NaN values
    valid_idx = ~series.isna()
    series = series[valid_idx]
    
    if len(series) < 2:  # If after dropping NaN values we have less than 2 points
        return 0.0
    
    if time is not None:
        time = time[valid_idx]
    else:
        time = np.arange(len(series))
    
    # Linear regression to get slope
    slope = np.polyfit(time, series, 1)[0]
    return slope

def engineer_features_from_timeseries(raw_timeseries_df, patient_id=None):
    """
    Convert raw time-series data (30-180 days) into engineered features for the model.
    
    Parameters:
    -----------
    raw_timeseries_df : pandas DataFrame
        Time-series data with columns like patient_id, timestamp, age, sex, etc.
        Each row is one observation at a specific time.
    patient_id : int or str, optional
        If provided, filters data to this patient_id
    
    Returns:
    --------
    pandas DataFrame
        One row with engineered features ready for prediction
    """
    # Filter to a specific patient if needed
    if patient_id is not None and 'patient_id' in raw_timeseries_df.columns:
        df = raw_timeseries_df[raw_timeseries_df['patient_id'] == patient_id].copy()
    else:
        df = raw_timeseries_df.copy()
    
    if len(df) == 0:
        raise ValueError("No data found for the specified patient_id")
    
    # Static features (take first value)
    static_features = ['age', 'sex', 'bmi', 'frailty_index', 
                      'comorbidity_diabetes', 'comorbidity_chf', 'comorbidity_ckd']
    
    result = {}
    for feature in static_features:
        if feature in df.columns:
            result[feature] = df[feature].iloc[0]
    
    # Available days
    result['available_days'] = len(df)
    
    # Time-series features
    timeseries_features = [
        'systolic_bp', 'diastolic_bp', 'heart_rate', 'weight',
        'hba1c', 'egfr', 'med_adherence', 'symptom_score'
    ]
    
    for feature in timeseries_features:
        if feature in df.columns:
            # Last value (most recent)
            result[f'{feature}_last'] = df[feature].iloc[-1] if not df[feature].isna().all() else np.nan
            
            # Mean value
            result[f'{feature}_mean'] = df[feature].mean() if not df[feature].isna().all() else np.nan
            
            # Slope (trend over time)
            result[f'{feature}_slope'] = compute_slope(df[feature])
    
    # Special cases
    if 'missed_refills' in df.columns:
        result['missed_refills'] = df['missed_refills'].sum() if not df['missed_refills'].isna().all() else np.nan
    
    if 'exercise_days' in df.columns:
        result['exercise_days'] = df['exercise_days'].mean() if not df['exercise_days'].isna().all() else np.nan
    
    return pd.DataFrame([result])

def preprocess_new_input(raw_timeseries_df, patient_id=None):
    """
    Process new patient time-series data and prepare it for the model.
    
    Parameters:
    -----------
    raw_timeseries_df : pandas DataFrame
        Raw time-series data for one or more patients
    patient_id : int or str, optional
        If provided, process only this specific patient
    
    Returns:
    --------
    pandas DataFrame
        Features ready for model prediction
    """
    # Engineer features
    engineered_df = engineer_features_from_timeseries(raw_timeseries_df, patient_id)
    
    # Convert 'sex' if it's still categorical
    if 'sex' in engineered_df.columns and engineered_df['sex'].dtype == 'object':
        engineered_df['sex'] = engineered_df['sex'].map({'M': 0, 'F': 1})
    
    # Ensure all required columns are present
    expected_columns = [
        'age', 'sex', 'bmi', 'frailty_index',
        'comorbidity_diabetes', 'comorbidity_chf', 'comorbidity_ckd',
        'available_days',
        'systolic_bp_last', 'systolic_bp_mean', 'systolic_bp_slope',
        'diastolic_bp_last', 'diastolic_bp_mean', 'diastolic_bp_slope',
        'heart_rate_last', 'heart_rate_mean', 'heart_rate_slope',
        'weight_last', 'weight_mean', 'weight_slope',
        'hba1c_last', 'hba1c_mean', 'hba1c_slope',
        'egfr_last', 'egfr_mean', 'egfr_slope',
        'med_adherence_last', 'med_adherence_mean', 'med_adherence_slope', 
        'missed_refills',
        'symptom_score_last', 'symptom_score_mean', 'symptom_score_slope',
        'exercise_days'
    ]
    
    for col in expected_columns:
        if col not in engineered_df.columns:
            engineered_df[col] = np.nan
    
    # Return only the expected columns in the expected order
    return engineered_df[expected_columns]

# Example usage:
# 1. Load time-series data for patients
# raw_data = pd.read_csv("patient_timeseries_data.csv")
# 
# 2. Process a specific patient
# patient_id = 12345
# patient_features = preprocess_new_input(raw_data, patient_id)
# 
# 3. Make prediction
# prediction = loaded_rsf.predict(patient_features)
# 
# 4. Get explanation
# explanation = explain_input_with_lime(patient_features)
