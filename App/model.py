
import pandas as pd
import numpy as np
import joblib
from lime.lime_tabular import LimeTabularExplainer
from feature_engineering import preprocess_new_input, engineer_features_from_timeseries

# LangChain imports (install with: pip install langchain openai)
try:
    from langchain.llms import OpenAI
    from langchain.prompts import PromptTemplate
    from langchain.chains import LLMChain
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False
    print("LangChain not installed. Install with: pip install langchain openai")


df = pd.read_csv("synthetic_chronic_care_patients_10k.csv")

X = df.drop(columns=['patient_id','event_flag','event_time_days','censor_flag','followup_days','available_days'])

if 'sex' in X.columns:
    X['sex'] = X['sex'].map({'M':0, 'F':1})

loaded_rsf = joblib.load("rsf_model.pkl")
print("Model loaded successfully")


pred_surv = loaded_rsf.predict(X)   
print(pred_surv[:5])


def predict_fn(X_input):
    X_input_df = pd.DataFrame(X_input, columns=X.columns)
    probs = []
    for i in range(X_input_df.shape[0]):
        fn = loaded_rsf.predict_survival_function(X_input_df.iloc[i:i+1], return_array=False)[0]
        if any(fn.x >= 90):
            probs.append(1 - fn(fn.x[fn.x >= 90][0]))
        else:
            probs.append(1 - fn.y[-1])
    return np.array(probs).reshape(-1, 1)

explainer = LimeTabularExplainer(
    X.values,
    feature_names=X.columns.tolist(),
    class_names=['risk'],
    mode='regression'
)


def explain_input_with_lime(new_input, num_features=5, num_samples=500, show=True):
    """
    Explain a new input sample using LIME.
    new_input: numpy array, pandas Series, or DataFrame row (single sample)
    """
    if isinstance(new_input, pd.Series):
        input_array = new_input.values
    elif isinstance(new_input, pd.DataFrame):
        input_array = new_input.iloc[0].values
    else:
        input_array = np.array(new_input)
    exp = explainer.explain_instance(
        input_array,
        predict_fn,
        num_features=num_features,
        num_samples=num_samples
    )
    if show:
        exp.show_in_notebook(show_table=True)
    return exp


def predict_and_explain_patient(timeseries_data, patient_id=None, num_features=5, show_explanation=True):
    """
    Process a patient's time-series data, make a prediction, and generate a LIME explanation.
    
    Parameters:
    -----------
    timeseries_data : pandas DataFrame
        Time-series data for a patient with raw columns
    patient_id : int or str, optional
        If provided, process only this specific patient from the dataframe
    num_features : int, default=5
        Number of features to include in the explanation
    show_explanation : bool, default=True
        Whether to display the explanation in a notebook
    
    Returns:
    --------
    tuple (prediction, explanation)
        prediction: Model prediction for the patient
        explanation: LIME explanation object
    """
    # Process time-series data into engineered features
    features = preprocess_new_input(timeseries_data, patient_id)
    
    # Make prediction
    prediction = loaded_rsf.predict(features)
    
    # Get explanation
    explanation = explain_input_with_lime(features, 
                                          num_features=num_features, 
                                          show=show_explanation)
    
    return prediction, explanation


def extract_lime_explanation(lime_explanation):
    """
    Extract LIME explanation results into a readable format.
    
    Parameters:
    -----------
    lime_explanation : LIME explanation object
        The explanation object returned by LIME
    
    Returns:
    --------
    dict : Dictionary containing formatted explanation data
    """
    # Get feature importance as list of (feature_name, weight) tuples
    feature_importance = lime_explanation.as_list()
    
    # Get prediction probability
    prediction_prob = lime_explanation.predict_proba
    
    # Format the explanation text
    explanation_text = "LIME Feature Importance Analysis:\n\n"
    explanation_text += f"Prediction probability: {prediction_prob[0]:.4f}\n\n"
    explanation_text += "Top contributing factors:\n"
    
    for i, (feature, weight) in enumerate(feature_importance[:5], 1):
        direction = "increases" if weight > 0 else "decreases"
        explanation_text += f"{i}. {feature}: {weight:.4f} ({direction} risk)\n"
    
    return {
        'feature_importance': feature_importance,
        'prediction_prob': prediction_prob[0] if prediction_prob is not None else None,
        'explanation_text': explanation_text,
        'top_features': feature_importance[:5]
    }


def generate_genai_explanation(lime_explanation, api_key=None, model_name="gpt-3.5-turbo"):
    """
    Generate a natural language explanation using GenAI based on LIME results.
    
    Parameters:
    -----------
    lime_explanation : LIME explanation object
        The explanation object returned by LIME
    api_key : str, optional
        API key for the language model (OpenAI, etc.)
    model_name : str, default="gpt-3.5-turbo"
        Name of the model to use
    
    Returns:
    --------
    str : Natural language explanation
    """
    if not LANGCHAIN_AVAILABLE:
        return "LangChain not available. Please install with: pip install langchain openai"
    
    # Extract LIME results
    lime_data = extract_lime_explanation(lime_explanation)
    
    # Create detailed prompt for medical context
    prompt_template = PromptTemplate(
        input_variables=["lime_results", "prediction_prob", "top_features"],
        template="""
You are a medical AI assistant explaining a chronic care risk prediction to healthcare professionals.

LIME Analysis Results:
Prediction Risk Score: {prediction_prob:.4f}

Top Contributing Factors:
{top_features}

Full Feature Analysis:
{lime_results}

Please provide a clear, professional explanation that includes:

1. **Risk Assessment Summary**: Interpret the risk score and what it means clinically.

2. **Key Risk Factors**: Explain the top 3-5 factors contributing to this patient's risk, including:
   - What each factor means in medical context
   - Whether it increases or decreases risk
   - The relative importance of each factor

3. **Clinical Insights**: Provide insights about:
   - Patterns in the risk factors
   - Potential interactions between factors
   - Areas of concern or reassurance

4. **Recommendations**: Suggest potential:
   - Monitoring priorities
   - Intervention areas
   - Follow-up considerations

Keep the explanation professional, accurate, and actionable for healthcare providers.
        """
    )
    
    # Format top features for the prompt
    top_features_text = ""
    for i, (feature, weight) in enumerate(lime_data['top_features'], 1):
        direction = "↑ increases" if weight > 0 else "↓ decreases"
        top_features_text += f"{i}. {feature}: {weight:.4f} ({direction} risk)\n"
    
    try:
        # Initialize the language model
        if api_key:
            llm = OpenAI(api_key=api_key, model_name=model_name, temperature=0.3)
        else:
            # Try to use environment variable or default
            llm = OpenAI(model_name=model_name, temperature=0.3)
        
        # Create the chain
        chain = LLMChain(llm=llm, prompt=prompt_template)
        
        # Generate explanation
        explanation = chain.run(
            lime_results=lime_data['explanation_text'],
            prediction_prob=lime_data['prediction_prob'],
            top_features=top_features_text
        )
        
        return explanation
        
    except Exception as e:
        return f"Error generating GenAI explanation: {str(e)}\n\nFallback LIME explanation:\n{lime_data['explanation_text']}"


def predict_explain_and_generate_summary(timeseries_data, patient_id=None, api_key=None, num_features=5):
    """
    Complete pipeline: predict, explain with LIME, and generate GenAI summary.
    
    Parameters:
    -----------
    timeseries_data : pandas DataFrame
        Time-series data for a patient with raw columns
    patient_id : int or str, optional
        If provided, process only this specific patient from the dataframe
    api_key : str, optional
        API key for GenAI model
    num_features : int, default=5
        Number of features to include in the explanation
    
    Returns:
    --------
    dict : Dictionary containing prediction, LIME explanation, and GenAI summary
    """
    # Get prediction and LIME explanation
    prediction, lime_exp = predict_and_explain_patient(
        timeseries_data, patient_id, num_features, show_explanation=False
    )
    
    # Generate GenAI explanation
    genai_summary = generate_genai_explanation(lime_exp, api_key)
    
    # Extract LIME data for structured output
    lime_data = extract_lime_explanation(lime_exp)
    
    return {
        'prediction': prediction,
        'risk_score': lime_data['prediction_prob'],
        'lime_explanation': lime_exp,
        'lime_summary': lime_data['explanation_text'],
        'genai_summary': genai_summary,
        'top_features': lime_data['top_features']
    }


