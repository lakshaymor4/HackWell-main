"""
Create test data in the raw time-series format (30-180 days per patient)
"""
import pandas as pd
import numpy as np

def create_raw_timeseries_test_data():
    """Create raw time-series test data matching the input format."""
    
    # Raw columns format as specified
    columns_raw = [
        # demographics / static
        "patient_id", "age", "sex", "bmi", "frailty_index",
        "comorbidity_diabetes", "comorbidity_chf", "comorbidity_ckd",
        
        # vitals (daily/encounter)
        "systolic_bp", "diastolic_bp", "heart_rate", "weight",
        
        # labs (periodic)
        "hba1c", "egfr",
        
        # treatment / adherence
        "med_adherence", "missed_refills",
        
        # symptoms / lifestyle
        "symptom_score", "exercise_days"
    ]
    
    data = []
    np.random.seed(42)  # For reproducible results
    
    # Patient 1: High-risk profile - 90 days of data
    patient_1_days = 90
    for day in range(patient_1_days):
        # Static features (same every day)
        row = {
            'patient_id': 'TEST_001',
            'age': 68,
            'sex': 'M',
            'bmi': 32.1,  # Obese
            'frailty_index': 0.45,  # High frailty
            'comorbidity_diabetes': 1,
            'comorbidity_chf': 1,  # Heart failure
            'comorbidity_ckd': 1,   # Kidney disease
        }
        
        # Time-varying vitals (with trends)
        row['systolic_bp'] = np.round(145 + np.random.normal(0, 10) + day * 0.1, 1)  # Increasing trend
        row['diastolic_bp'] = np.round(88 + np.random.normal(0, 5) + day * 0.05, 1)
        row['heart_rate'] = np.round(78 + np.random.normal(0, 8), 1)
        row['weight'] = np.round(95 + day * 0.1 + np.random.normal(0, 1), 1)  # Weight gain
        
        # Labs (measured less frequently, with some missing values)
        if day % 7 == 0:  # Weekly labs
            row['hba1c'] = np.round(7.8 + np.random.normal(0, 0.3), 1)  # Poor diabetes control
            row['egfr'] = np.round(max(20, 42 - day * 0.1 + np.random.normal(0, 3)), 1)  # Declining kidney
        else:
            row['hba1c'] = np.nan
            row['egfr'] = np.nan
        
        # Treatment adherence
        row['med_adherence'] = np.round(np.random.uniform(0.6, 0.85), 2)  # Poor adherence
        row['missed_refills'] = 1 if np.random.random() < 0.3 else 0  # 30% chance of missed refill
        
        # Symptoms and lifestyle
        row['symptom_score'] = np.random.randint(4, 8)  # High symptoms
        row['exercise_days'] = np.random.randint(0, 2)   # Low exercise
        
        data.append(row)
    
    # Patient 2: Lower-risk profile - 60 days of data
    patient_2_days = 60
    for day in range(patient_2_days):
        # Static features (same every day)
        row = {
            'patient_id': 'TEST_002', 
            'age': 55,
            'sex': 'F',
            'bmi': 24.5,  # Normal weight
            'frailty_index': 0.15,  # Low frailty
            'comorbidity_diabetes': 0,
            'comorbidity_chf': 0,
            'comorbidity_ckd': 0,
        }
        
        # Time-varying vitals (stable)
        row['systolic_bp'] = np.round(125 + np.random.normal(0, 8), 1)  # Normal BP
        row['diastolic_bp'] = np.round(78 + np.random.normal(0, 5), 1)
        row['heart_rate'] = np.round(68 + np.random.normal(0, 6), 1)
        row['weight'] = np.round(65 + np.random.normal(0, 1), 1)  # Stable weight
        
        # Labs (weekly)
        if day % 7 == 0:
            row['hba1c'] = np.round(5.8 + np.random.normal(0, 0.2), 1)  # Normal glucose
            row['egfr'] = np.round(85 + np.random.normal(0, 5), 1)  # Good kidney function
        else:
            row['hba1c'] = np.nan
            row['egfr'] = np.nan
        
        # Treatment adherence
        row['med_adherence'] = np.round(np.random.uniform(0.9, 0.99), 2)  # Good adherence
        row['missed_refills'] = 1 if np.random.random() < 0.05 else 0  # 5% chance of missed refill
        
        # Symptoms and lifestyle
        row['symptom_score'] = np.random.randint(1, 4)  # Low symptoms
        row['exercise_days'] = np.random.randint(3, 6)  # Active
        
        data.append(row)
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Save to Excel
    filename = 'raw_timeseries_test_data.xlsx'
    df.to_excel(filename, index=False)
    
    print(f"Raw time-series test data created: {filename}")
    print(f"Patient TEST_001: {patient_1_days} days of data (high-risk profile)")
    print(f"Patient TEST_002: {patient_2_days} days of data (lower-risk profile)")
    print(f"Columns: {df.columns.tolist()}")
    print(f"\nSample data for TEST_001:")
    print(df[df['patient_id'] == 'TEST_001'].head(3))
    
    return filename

if __name__ == "__main__":
    create_raw_timeseries_test_data()
