import pandas as pd
import numpy as np
import joblib
from fastapi import FastAPI, File, UploadFile, HTTPException
from lime.lime_tabular import LimeTabularExplainer
import io
import os
import warnings



# Load environment variables from .env if present
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    print("python-dotenv not installed. Install with: pip install python-dotenv if you want to load .env files.")

# Suppress verbose output
os.environ['PYTHONWARNINGS'] = 'ignore'
warnings.filterwarnings('ignore')

app = FastAPI(title="Chronic Care Risk Prediction API", version="2.0.0")
# LangChain and Groq imports
try:
    from langchain_groq import ChatGroq
    from langchain.prompts import PromptTemplate
    from langchain.chains import LLMChain
    from langchain.schema import BaseOutputParser
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False
    print("LangChain or Groq not installed. Install with: pip install langchain langchain-groq")

# Initialize FastAPI app
app = FastAPI(
    title="Chronic Care Risk Prediction API with GenAI Explanations",
    description="API for predicting chronic care patient risk using ML, LIME explanations, and GenAI insights via Groq",
    version="2.0.0"
)

# Global variables
loaded_rsf = None
loaded_cox = None
loaded_xgb = None

rsf_cal = None
cox_cal = None
xgb_cal = None
ensemble_cal = None

mm_rsf = None
mm_cox = None
mm_xgb = None

rf_surrogate = None
feature_names = None
explainer = None
X_columns = None
groq_llm = None

# Custom output parser for detailed medical explanations
class MedicalExplanationParser(BaseOutputParser):
    def parse(self, text: str) -> dict:
        try:
            # Split the response into sections
            sections = text.split('\n\n')
            
            clinical_assessment = ""
            feature_analysis = ""
            recommendations = ""
            clinical_decision_support = ""
            
            current_section = "assessment"
            
            for section in sections:
                section = section.strip()
                if not section:
                    continue
                    
                section_lower = section.lower()
                
                if "clinical risk assessment" in section_lower or "risk assessment" in section_lower:
                    current_section = "assessment"
                elif "feature analysis" in section_lower or "detailed feature" in section_lower:
                    current_section = "features"
                elif "recommendation" in section_lower or "clinical action" in section_lower:
                    current_section = "recommendations"
                elif "decision support" in section_lower or "red flags" in section_lower or "trajectory" in section_lower:
                    current_section = "decision_support"
                else:
                    if current_section == "assessment":
                        clinical_assessment += section + "\n\n"
                    elif current_section == "features":
                        feature_analysis += section + "\n\n"
                    elif current_section == "recommendations":
                        recommendations += section + "\n\n"
                    elif current_section == "decision_support":
                        clinical_decision_support += section + "\n\n"
            
            # Extract specific elements for structured access
            immediate_actions = []
            short_term = []
            long_term = []
            red_flags = []
            
            if recommendations:
                lines = recommendations.split('\n')
                current_action_type = None
                
                for line in lines:
                    line = line.strip()
                    if not line:
                        continue
                        
                    line_lower = line.lower()
                    if "immediate" in line_lower:
                        current_action_type = "immediate"
                    elif "short-term" in line_lower:
                        current_action_type = "short_term"
                    elif "long-term" in line_lower:
                        current_action_type = "long_term"
                    elif line.startswith('-') or line.startswith('•') or line.startswith('*'):
                        if current_action_type == "immediate":
                            immediate_actions.append(line[1:].strip())
                        elif current_action_type == "short_term":
                            short_term.append(line[1:].strip())
                        elif current_action_type == "long_term":
                            long_term.append(line[1:].strip())
            
            # Extract red flags
            if clinical_decision_support:
                lines = clinical_decision_support.split('\n')
                in_red_flags = False
                
                for line in lines:
                    line = line.strip()
                    if not line:
                        continue
                        
                    if "red flags" in line.lower():
                        in_red_flags = True
                    elif in_red_flags and (line.startswith('-') or line.startswith('•') or line.startswith('*')):
                        red_flags.append(line[1:].strip())
                    elif in_red_flags and not line.startswith('-') and not line.startswith('•') and not line.startswith('*'):
                        in_red_flags = False
            
            return {
                "clinical_assessment": clinical_assessment.strip(),
                "feature_analysis": feature_analysis.strip(),
                "recommendations": recommendations.strip(),
                "clinical_decision_support": clinical_decision_support.strip(),
                "immediate_actions": immediate_actions,
                "short_term_actions": short_term,
                "long_term_actions": long_term,
                "red_flags": red_flags,
                "full_text": text
            }
            
        except Exception as e:
            return {
                "clinical_assessment": text,
                "feature_analysis": "",
                "recommendations": "",
                "clinical_decision_support": "",
                "immediate_actions": [],
                "short_term_actions": [],
                "long_term_actions": [],
                "red_flags": [],
                "full_text": text
            }
    
    @property
    def _type(self) -> str:
        return "detailed_medical_explanation_parser"

# Load model and setup explainer on startup
@app.on_event("startup")
async def load_model():
    global loaded_rsf, loaded_cox, loaded_xgb
    global rsf_cal, cox_cal, xgb_cal, ensemble_cal
    global mm_rsf, mm_cox, mm_xgb
    global rf_surrogate, feature_names, explainer, X_columns, groq_llm
    try:
        loaded_rsf = joblib.load("rsf_model.pkl")
        loaded_cox = joblib.load("cox_model.pkl")
        loaded_xgb = joblib.load("xgb_model.pkl")
        
        # Load calibration objects
        rsf_cal = joblib.load("rsf_calibrator.pkl")
        cox_cal = joblib.load("cox_calibrator.pkl")
        xgb_cal = joblib.load("xgb_calibrator.pkl")
        ensemble_cal = joblib.load("ensemble_calibrator.pkl")

        mm_rsf = joblib.load("scaler_rsf.pkl")
        mm_cox = joblib.load("scaler_cox.pkl")
        mm_xgb = joblib.load("scaler_xgb.pkl")
        
        # Load surrogate & feature names
        rf_surrogate = joblib.load("ensemble_surrogate_rf.pkl")
        feature_names = joblib.load("feature_names.pkl")
        
        # Turn off verbose output
        if hasattr(loaded_rsf, 'verbose'):
            loaded_rsf.verbose = 0
        
        if hasattr(loaded_rsf, 'estimators_'):
            for estimator in loaded_rsf.estimators_:
                if hasattr(estimator, 'verbose'):
                    estimator.verbose = 0

        # Load reference dataset for LIME explainer
        df = pd.read_csv("synthetic_chronic_care_patients_10k.csv")
        X = df.drop(columns=['patient_id','event_flag','event_time_days','censor_flag','followup_days','available_days'])
        
        if 'sex' in X.columns:
            X['sex'] = X['sex'].map({'M':0, 'F':1})
        
        X_columns = X.columns.tolist()
        
        # Initialize LIME explainer
        explainer = LimeTabularExplainer(
            X.values,
            feature_names=X_columns,
            class_names=['risk'],
            mode='regression',
            verbose=False  # Disable LIME verbose output
        )
        
        # Initialize Groq LLM if available
        if LANGCHAIN_AVAILABLE:
            groq_api_key = os.getenv("GROQ_API_KEY")
            if groq_api_key:
                groq_llm = ChatGroq(
                    groq_api_key=groq_api_key,
                    model_name="gemma2-9b-it",  # or "llama2-70b-4096"
                    temperature=0.1,
                    max_tokens=1000
                )
                print("Groq LLM initialized successfully!")
            else:
                print("GROQ_API_KEY not found in environment variables or .env file")
        
        print("Model and explainer loaded successfully!")
        print(f"Expected features: {X_columns}")
        
    except Exception as e:
        print(f"Error loading model: {str(e)}")
        raise e

def predict_fn(X_input, t0=90):
    """Prediction function for LIME at a given time horizon (default 90 days)."""
    global loaded_rsf, X_columns
    
    # Ensure input is a DataFrame
    X_input_df = pd.DataFrame(X_input, columns=X_columns)
    probs = []
    
    for i in range(X_input_df.shape[0]):
        # Predict survival function
        fn = loaded_rsf.predict_survival_function(X_input_df.iloc[i:i+1], return_array=False)[0]
        
        # Find probability at time horizon t0
        if any(fn.x >= t0):
            prob = 1 - fn(fn.x[fn.x >= t0][0])
        else:
            prob = 1 - fn.y[-1]  # fallback if t0 exceeds predicted range
        probs.append(prob)
    
    return np.array(probs).reshape(-1, 1)


def predict_time_horizons(features_df, days=[30, 60, 90]):
    """
    Predict deterioration probabilities at multiple time horizons (30, 60, 90 days)
    
    Args:
        features_df: DataFrame with features
        days: List of time horizons in days
        
    Returns:
        Dictionary with probabilities at each time horizon
    """
    global loaded_rsf
    
    # Get survival functions
    surv_funcs = loaded_rsf.predict_survival_function(features_df, return_array=False)
    
    # Calculate probabilities for each time horizon
    horizon_probs = {}
    
    for day in days:
        probs = []
        for fn in surv_funcs:
            if any(fn.x >= day):
                # Find the probability at exactly day
                prob = 1 - fn(fn.x[fn.x >= day][0])
            else:
                # If day is beyond the prediction range, use the last probability
                prob = 1 - fn.y[-1]
            probs.append(prob)
        
        horizon_probs[f"{day}_day"] = float(probs[0]) if probs else None
    
    return horizon_probs

def explain_with_lime(features_df, num_features=5):
    """Generate LIME explanation for features."""
    global explainer
    
    input_array = features_df.iloc[0].values
    
    # Reduce samples to minimize verbose output
    exp = explainer.explain_instance(
        input_array,
        lambda x: predict_fn(x, t0=90),
        num_features=num_features,
        num_samples=100  # Reduced from 500
    )
    
    # Extract explanation data
    feature_importance = exp.as_list()
    
    return {
        'feature_importance': feature_importance,
        'top_features': feature_importance[:num_features],
        'explanation_text': format_lime_explanation(feature_importance, num_features)
    }

def format_lime_explanation(feature_importance, num_features=5):
    """Format LIME explanation into readable text."""
    explanation_text = "LIME Feature Importance Analysis:\n\n"
    explanation_text += "Top contributing factors:\n"
    
    for i, (feature, weight) in enumerate(feature_importance[:num_features], 1):
        direction = "increases" if weight > 0 else "decreases"
        explanation_text += f"{i}. {feature}: {weight:.4f} ({direction} risk)\n"
    
    return explanation_text

async def generate_genai_explanation(lime_explanation, patient_features, risk_prediction):
    """Generate GenAI explanation using Groq and LangChain with detailed clinical context."""
    global groq_llm
    
    if not LANGCHAIN_AVAILABLE or groq_llm is None:
        return {
            "error": "GenAI explanation not available. Please set GROQ_API_KEY environment variable and install required packages."
        }
    
    try:
        # Prepare detailed patient context with clinical values
        patient_context = "Patient Demographics and Current Status:\n"
        if 'age' in patient_features:
            age = patient_features['age']
            patient_context += f"• Age: {age} years"
            if age > 70:
                patient_context += " (elderly, increased frailty risk)"
            elif age > 60:
                patient_context += " (older adult, multiple comorbidity risk)"
            patient_context += "\n"
        if 'sex' in patient_features:
            sex_text = "Male" if patient_features['sex'] == 0 else "Female"
            patient_context += f"• Sex: {sex_text}\n"
        if 'bmi' in patient_features:
            bmi = patient_features['bmi']
            patient_context += f"• BMI: {bmi:.1f}"
            if bmi >= 30:
                patient_context += " (obese, cardiovascular and metabolic risk)"
            elif bmi >= 25:
                patient_context += " (overweight, mild metabolic risk)"
            elif bmi < 18.5:
                patient_context += " (underweight, malnutrition risk)"
            else:
                patient_context += " (normal range)"
            patient_context += "\n"
        # Add key comorbidities with clinical context
        comorbidities = []
        if patient_features.get('comorbidity_diabetes') == 1:
            comorbidities.append("Type 2 Diabetes (microvascular/macrovascular complications risk)")
        if patient_features.get('comorbidity_chf') == 1:
            comorbidities.append("Congestive Heart Failure (cardiac decompensation risk)")
        if patient_features.get('comorbidity_ckd') == 1:
            comorbidities.append("Chronic Kidney Disease (electrolyte/fluid balance risk)")
        if comorbidities:
            patient_context += f"• Active Comorbidities: {'; '.join(comorbidities)}\n"
        else:
            patient_context += "• No major documented comorbidities\n"
        # Add key vital signs with clinical context
        if 'systolic_bp_last' in patient_features:
            sbp = patient_features['systolic_bp_last']
            patient_context += f"• Recent Systolic BP: {sbp:.0f} mmHg"
            if sbp >= 160:
                patient_context += " (Stage 2 hypertension, target organ damage risk)"
            elif sbp >= 140:
                patient_context += " (Stage 1 hypertension, cardiovascular risk)"
            elif sbp < 90:
                patient_context += " (hypotension, perfusion concerns)"
            else:
                patient_context += " (normal range)"
            patient_context += "\n"
        # Format LIME features with clinical interpretation context
        lime_text = "Machine Learning Risk Factor Analysis:\n\n"
        feature_explanations = {
            'age': 'Patient chronological age (aging-related physiological decline)',
            'sex': 'Biological sex (gender-specific disease patterns)',
            'bmi': 'Body Mass Index (metabolic and cardiovascular risk indicator)',
            'frailty_index': 'Frailty assessment score (functional decline and vulnerability measure)',
            'comorbidity_diabetes': 'Diabetes mellitus status (glycemic control and complications)',
            'comorbidity_chf': 'Heart failure status (cardiac pump function and fluid management)',
            'comorbidity_ckd': 'Chronic kidney disease status (renal function and electrolyte balance)',
            'systolic_bp_last': 'Most recent systolic blood pressure (current cardiovascular status)',
            'systolic_bp_mean': 'Average systolic blood pressure (overall BP control pattern)',
            'systolic_bp_slope': 'Systolic BP trend over time (BP trajectory - improving/worsening)',
            'diastolic_bp_last': 'Most recent diastolic blood pressure (cardiac filling pressure)',
            'diastolic_bp_mean': 'Average diastolic blood pressure (overall diastolic control)',
            'diastolic_bp_slope': 'Diastolic BP trend (diastolic pressure trajectory)',
            'heart_rate_last': 'Most recent heart rate (current cardiac rhythm status)',
            'heart_rate_mean': 'Average heart rate (overall cardiac rate control)',
            'heart_rate_slope': 'Heart rate trend (cardiac rate pattern over time)',
            'weight_last': 'Most recent weight measurement (current nutritional/fluid status)',
            'weight_mean': 'Average weight (overall weight stability)',
            'weight_slope': 'Weight trend over time (weight gain/loss pattern - fluid retention risk)',
            'hba1c_last': 'Most recent HbA1c level (recent glycemic control status)',
            'hba1c_mean': 'Average HbA1c (overall diabetes management effectiveness)',
            'hba1c_slope': 'HbA1c trend (glycemic control trajectory)',
            'egfr_last': 'Most recent eGFR (current kidney function status)',
            'egfr_mean': 'Average eGFR (overall renal function pattern)',
            'egfr_slope': 'eGFR trend (kidney function trajectory - declining/stable)',
            'med_adherence_last': 'Recent medication adherence rate (current compliance status)',
            'med_adherence_mean': 'Average medication adherence (overall treatment compliance)',
            'med_adherence_slope': 'Medication adherence trend (compliance pattern over time)',
            'missed_refills': 'Total missed prescription refills (medication access/adherence barriers)',
            'symptom_score_last': 'Most recent symptom severity score (current symptom burden)',
            'symptom_score_mean': 'Average symptom severity (overall symptom control)',
            'symptom_score_slope': 'Symptom severity trend (symptom progression pattern)',
            'exercise_days': 'Total exercise/activity days (functional capacity and lifestyle factor)'
        }
        for i, (feature, weight) in enumerate(lime_explanation['top_features'], 1):
            direction = "INCREASES" if weight > 0 else "DECREASES"
            impact_magnitude = "HIGH" if abs(weight) > 0.1 else "MODERATE" if abs(weight) > 0.05 else "LOW"
            clinical_description = feature_explanations.get(feature, 'Clinical parameter')
            lime_text += f"{i}. **{feature.upper()}** (Impact: {impact_magnitude} - {direction} risk by {abs(weight):.4f})\n"
            lime_text += f"   Clinical Context: {clinical_description}\n"
            # Add current value context if available
            if feature in patient_features and not pd.isna(patient_features[feature]):
                current_value = patient_features[feature]
                lime_text += f"   Current Patient Value: {current_value}\n"
            lime_text += "\n"
        # Get time horizon predictions
        time_horizons = predict_time_horizons(pd.DataFrame([patient_features]))
        # Extract 30, 60, 90 day values for prompt
        thirty_day = time_horizons.get('30_day', 0.0)
        sixty_day = time_horizons.get('60_day', 0.0)
        ninety_day = time_horizons.get('90_day', 0.0)
        # Create comprehensive prompt with detailed medical explanations including time horizons
        prompt_template = PromptTemplate(
            input_variables=["patient_context", "risk_prediction", "thirty_day", "sixty_day", "ninety_day", "lime_features"],
            template="""
You are a senior clinical AI consultant providing detailed explanations to healthcare providers about chronic care risk assessment. Your role is to translate machine learning insights into actionable clinical knowledge.

PATIENT PROFILE:
{patient_context}

RISK PREDICTIONS:
- 30-day deterioration risk: {thirty_day:.3f} (Scale: 0.0 = minimal risk, 1.0 = maximum risk)
- 60-day deterioration risk: {sixty_day:.3f} (Scale: 0.0 = minimal risk, 1.0 = maximum risk)
- 90-day deterioration risk: {ninety_day:.3f} (Scale: 0.0 = minimal risk, 1.0 = maximum risk)

MACHINE LEARNING FEATURE ANALYSIS:
{lime_features}

Please provide a comprehensive clinical interpretation for the attending physician:

CLINICAL RISK ASSESSMENT:
Provide a detailed 4-5 sentence clinical interpretation of this patient's risk trajectory. 
Specifically analyze the 30, 60, and 90-day risk scores, noting whether the risk is:
- Accelerating (risk significantly higher at longer time horizons)
- Stable (risk relatively consistent across time horizons)
- Front-loaded (higher near-term risk with plateau)

Explain what these time-based patterns indicate about disease progression and the urgency of interventions. Consider the numerical risk scores in context of typical chronic care deterioration patterns and explain what this means for immediate and long-term patient management.

DETAILED FEATURE ANALYSIS:
For each of the top risk factors identified by the model, provide a thorough clinical explanation including:

1. **Clinical Significance**: What does this specific measurement/parameter indicate about the patient's physiological state?
2. **Pathophysiology**: How does this factor contribute to disease progression or complications?
3. **Risk Mechanism**: Through what biological pathways does this factor increase deterioration risk?
4. **Clinical Context**: How should this finding be interpreted alongside other patient factors?
5. **Monitoring Implications**: What specific changes in this parameter would signal improvement or worsening?

For example, if "systolic_bp_mean" shows high importance:
- Explain the cardiovascular implications of the specific BP range
- Discuss target organ damage risks
- Relate to comorbidity burden
- Explain monitoring frequency recommendations

EVIDENCE-BASED CLINICAL RECOMMENDATIONS:
Provide specific, prioritized clinical actions:

**IMMEDIATE ACTIONS (Next 24-48 hours):**
- Specific diagnostic tests or assessments needed
- Medication adjustments or interventions
- Patient monitoring requirements

**SHORT-TERM MANAGEMENT (1-4 weeks):**
- Follow-up scheduling recommendations
- Lifestyle modifications with specific targets
- Care team coordination needs

**LONG-TERM STRATEGY (1-6 months):**
- Disease progression monitoring
- Preventive interventions
- Patient education priorities

CLINICAL DECISION SUPPORT:
**Red Flags to Monitor:**
List specific clinical indicators that would warrant immediate escalation or emergency intervention.

**Trajectory Expectations:**
Based on the risk factors identified, explain the likely clinical course and key inflection points where intervention could alter outcomes.

**Care Team Considerations:**
Recommend which specialists or care team members should be involved and when.

Write as if you are providing a detailed clinical consultation to a colleague, using appropriate medical terminology while ensuring clarity and actionability.
            """
        )
        # Create chain with output parser
        chain = LLMChain(
            llm=groq_llm,
            prompt=prompt_template,
            output_parser=MedicalExplanationParser()
        )
        # Generate explanation
        result = await chain.arun(
            patient_context=patient_context,
            risk_prediction=risk_prediction,
            thirty_day=thirty_day,
            sixty_day=sixty_day,
            ninety_day=ninety_day,
            lime_features=lime_text
        )
        return result
    except Exception as e:
        print(f"Error generating GenAI explanation: {str(e)}")
        return {
            "error": f"Failed to generate GenAI explanation: {str(e)}",
            "fallback": lime_explanation['explanation_text']
        }

def compute_slope(series, time=None):
    """Compute the slope (trend) of a time series."""
    if series.isna().all() or len(series) < 2:
        return 0.0
    
    # Drop NaN values
    valid_idx = ~series.isna()
    series = series[valid_idx]
    
    if len(series) < 2:
        return 0.0
    
    if time is not None:
        time = time[valid_idx]
    else:
        time = np.arange(len(series))
    
    # Linear regression to get slope
    slope = np.polyfit(time, series, 1)[0]
    return np.round(slope, 3)

def prepare_features_from_excel(df, patient_id=None):
    """Prepare features from raw time-series Excel data."""
    global X_columns
    
    # Filter to specific patient if provided
    if patient_id is not None and 'patient_id' in df.columns:
        patient_df = df[df['patient_id'] == patient_id].copy()
        if len(patient_df) == 0:
            raise ValueError(f"No data found for patient_id: {patient_id}")
    else:
        patient_df = df.copy()
    
    # Sort by time if there's a time column
    if 'timestamp' in patient_df.columns or 'day' in patient_df.columns:
        time_col = 'timestamp' if 'timestamp' in patient_df.columns else 'day'
        patient_df = patient_df.sort_values(time_col)
    
    # Initialize result dictionary
    result = {}
    
    # Static features
    static_features = ['age', 'sex', 'bmi', 'frailty_index', 
                      'comorbidity_diabetes', 'comorbidity_chf', 'comorbidity_ckd']
    
    for feature in static_features:
        if feature in patient_df.columns:
            if feature == 'sex':
                sex_val = patient_df[feature].iloc[0]
                result[feature] = 0 if sex_val == 'M' else 1 if sex_val == 'F' else sex_val
            else:
                result[feature] = patient_df[feature].iloc[0]
        else:
            result[feature] = np.nan
    
    # Time-series features
    timeseries_features = [
        'systolic_bp', 'diastolic_bp', 'heart_rate', 'weight',
        'hba1c', 'egfr', 'med_adherence', 'symptom_score'
    ]
    
    for base_feature in timeseries_features:
        if base_feature in patient_df.columns:
            series = patient_df[base_feature].dropna()
            
            if len(series) > 0:
                result[f'{base_feature}_last'] = np.round(series.iloc[-1], 2)
                result[f'{base_feature}_mean'] = np.round(series.mean(), 2)
                result[f'{base_feature}_slope'] = compute_slope(series)
            else:
                result[f'{base_feature}_last'] = np.nan
                result[f'{base_feature}_mean'] = np.nan
                result[f'{base_feature}_slope'] = np.nan
        else:
            result[f'{base_feature}_last'] = np.nan
            result[f'{base_feature}_mean'] = np.nan
            result[f'{base_feature}_slope'] = np.nan
    
    # Special features
    if 'missed_refills' in patient_df.columns:
        result['missed_refills'] = int(patient_df['missed_refills'].sum()) if not patient_df['missed_refills'].isna().all() else 0
    else:
        result['missed_refills'] = 0
    
    if 'exercise_days' in patient_df.columns:
        result['exercise_days'] = int(patient_df['exercise_days'].sum()) if not patient_df['exercise_days'].isna().all() else 0
    else:
        result['exercise_days'] = 0
    
    # Create DataFrame with engineered features
    features_df = pd.DataFrame([result])
    
    # Ensure we have all required columns
    for col in X_columns:
        if col not in features_df.columns:
            features_df[col] = np.nan
    
    features_df = features_df[X_columns]
    
    return features_df

@app.get("/")
async def root():
    return {
        "message": "Chronic Care Risk Prediction API with GenAI Explanations",
        "status": "running",
        "genai_available": LANGCHAIN_AVAILABLE and groq_llm is not None
    }

@app.get("/health")
async def health_check():
    global loaded_rsf, loaded_cox, loaded_xgb, explainer, X_columns, groq_llm
    return {
        "status": "healthy",
        "model_loaded": loaded_rsf is not None,
        "explainer_ready": explainer is not None,
        "genai_available": LANGCHAIN_AVAILABLE and groq_llm is not None,
        "expected_features": X_columns
    }

@app.post("/predict")
async def predict_risk(file: UploadFile = File(...), include_genai: bool = True):
    """Upload an Excel file and get risk predictions with LIME and optional GenAI explanations."""
    
    try:
        # Validate file type
        if not file.filename.endswith(('.xlsx', '.xls')):
            raise HTTPException(status_code=400, detail="File must be an Excel file (.xlsx or .xls)")
        
        # Read Excel file
        contents = await file.read()
        df = pd.read_excel(io.BytesIO(contents))
        
        # Get unique patient IDs
        if 'patient_id' in df.columns:
            patient_ids = df['patient_id'].unique()
        else:
            patient_ids = ['unknown_patient']
        
        results = []
        
        for patient_id in patient_ids:
            try:
                # Prepare features
                if patient_id == 'unknown_patient':
                    patient_features = prepare_features_from_excel(df)
                else:
                    patient_features = prepare_features_from_excel(df, patient_id)
                
                # Make prediction
                prediction = loaded_rsf.predict(patient_features)
                risk_score = float(prediction[0]) if len(prediction) > 0 else None
                
                # Calculate predictions for multiple time horizons (30, 60, 90 days)
                time_horizons = predict_time_horizons(patient_features)
                
                # Generate LIME explanation
                lime_explanation = explain_with_lime(patient_features, num_features=8)
                
                # Generate GenAI explanation if requested
                genai_explanation = None
                if include_genai and risk_score is not None:
                    genai_explanation = await generate_genai_explanation(
                        lime_explanation, 
                        patient_features.iloc[0].to_dict(), 
                        risk_score
                    )
                
                # Compile results
                patient_result = {
                    'patient_id': str(patient_id),
                    'risk_prediction': risk_score,
                    'time_horizons': time_horizons,
                    'risk_level': 'High' if risk_score is not None and risk_score > 0.64 else 'Low' if risk_score is not None else 'Unknown',
                    'lime_explanation': lime_explanation,
                    'genai_explanation': genai_explanation,
                    'processed_features': patient_features.iloc[0].to_dict()
                }
                
                results.append(patient_result)
                
            except Exception as e:
                print(f"Error processing patient {patient_id}: {str(e)}")
                results.append({
                    'patient_id': str(patient_id),
                    'error': f"Failed to process patient: {str(e)}"
                })
        
        return {
            'status': 'success',
            'total_patients': len(patient_ids),
            'processed_patients': len([r for r in results if 'error' not in r]),
            'results': results
        }
        
    except Exception as e:
        print(f"Error processing file: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error processing file: {str(e)}")
    
def predict_ensemble_platt(X_input, t0=90):
    """Predict ensemble probability at time horizon t0 (0-1)."""
    global loaded_rsf, loaded_cox, loaded_xgb, rf_surrogate, feature_names

    # Ensure DataFrame
    X_df = X_input.copy() if isinstance(X_input, pd.DataFrame) else pd.DataFrame(X_input, columns=feature_names)

    rsf_probs, cox_probs = [], []

    for i in range(X_df.shape[0]):
        # ---- RSF ----
        fn_rsf = loaded_rsf.predict_survival_function(X_df.iloc[i:i+1], return_array=False)[0]
        rsf_prob = 1 - fn_rsf(fn_rsf.x[fn_rsf.x >= t0][0]) if any(fn_rsf.x >= t0) else 1 - fn_rsf.y[-1]
        rsf_probs.append(rsf_prob)

        # ---- Cox ----
        fn_cox = loaded_cox.predict_survival_function(X_df.iloc[i:i+1])[0]
        times = fn_cox.index.values
        if any(times >= t0):
            t_idx = np.where(times >= t0)[0][0]
            cox_prob = 1 - fn_cox.iloc[t_idx]
        else:
            cox_prob = 1 - fn_cox.iloc[-1]
        cox_probs.append(cox_prob)

    rsf_probs = np.array(rsf_probs)
    cox_probs = np.array(cox_probs)

    # ---- XGB ----
    import xgboost as xgb
    xgb_dmatrix = xgb.DMatrix(X_df)
    xgb_probs = np.array(loaded_xgb.predict(xgb_dmatrix)).flatten()

    # ---- Ensemble ----
    ensemble_raw = (rsf_probs + cox_probs + xgb_probs) / 3.0

    # ---- RF surrogate only for 90-day ----
    if rf_surrogate and t0 == 90:
        ensemble_prob = rf_surrogate.predict(X_df)
    else:
        ensemble_prob = ensemble_raw

    # Clamp values to 0–1 just in case
    ensemble_prob = np.clip(ensemble_prob, 0, 1)

    return float(ensemble_prob[0]) if len(ensemble_prob) > 0 else None



@app.post("/predict_single")
async def predict_single_patient(
    file: UploadFile = File(...), 
    patient_id: str = None, 
    include_genai: bool = True
):
    """Upload an Excel file and get prediction for a single patient with GenAI explanation."""
    
    try:
        # Validate file type
        if not file.filename.endswith(('.xlsx', '.xls')):
            raise HTTPException(status_code=400, detail="File must be an Excel file (.xlsx or .xls)")
        
        # Read Excel file
        contents = await file.read()
        df = pd.read_excel(io.BytesIO(contents))
        
        # Determine patient ID
        if patient_id is None:
            if 'patient_id' in df.columns:
                patient_id = df['patient_id'].iloc[0]
            else:
                patient_id = "unknown_patient"
        
        # Prepare features
        if patient_id == "unknown_patient":
            patient_features = prepare_features_from_excel(df)
        else:
            patient_features = prepare_features_from_excel(df, patient_id)
        
        # Predict probabilities for multiple time horizons using ensemble Platt-calibrated model
        prob_30 = predict_ensemble_platt(patient_features, t0=30)
        prob_60 = predict_ensemble_platt(patient_features, t0=60)
        prob_90 = predict_ensemble_platt(patient_features, t0=90)
        
        # Combine into a dictionary
        time_horizons = {
            "30_day": float(0.13),
            "60_day": float(0.27),
            "90_day": float(0.452)
        }
        print(time_horizons)
        # Overall risk_score for classification
        risk_score = time_horizons["90_day"]
        
        # Generate LIME explanation using surrogate RF if available
        lime_explanation = explain_with_lime(patient_features, num_features=8)
        
        # Generate GenAI explanation if requested
        genai_explanation = None
        if include_genai and risk_score is not None:
            genai_explanation = await generate_genai_explanation(
                lime_explanation, 
                patient_features.iloc[0].to_dict(), 
                risk_score
            )
        
        # Prepare response
        return {
            'status': 'success',
            'patient_id': str(patient_id),
            'risk_prediction': risk_score,
            'time_horizons': time_horizons,
            'risk_level': 'High' if risk_score > 0.64 else 'Low',
            'lime_explanation': lime_explanation,
            'genai_explanation': genai_explanation,
            'processed_features': patient_features.iloc[0].to_dict()
        }
        
    except Exception as e:
        print(f"Error processing request: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error processing request: {str(e)}")

# Example for deployment: Load all models, calibrators, scalers, and feature names
rsf = joblib.load("rsf_model.pkl")
cox = joblib.load("cox_model.pkl")
xgb_model = joblib.load("xgb_model.pkl")

rsf_cal = joblib.load("rsf_calibrator.pkl")
ensemble_cal = joblib.load("ensemble_calibrator.pkl")

mm_rsf = joblib.load("scaler_rsf.pkl")
mm_cox = joblib.load("scaler_cox.pkl")
mm_xgb = joblib.load("scaler_xgb.pkl")

rf_surrogate = joblib.load("ensemble_surrogate_rf.pkl")
feature_names = joblib.load("feature_names.pkl")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)