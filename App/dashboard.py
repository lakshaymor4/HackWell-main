"""
Comprehensive Chronic Care Risk Prediction Dashboard
Displays all outputs from the Enhanced Clinical Explanation System
"""
import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import numpy as np
from datetime import datetime
import time

# Page configuration
st.set_page_config(
    page_title="🏥 Chronic Care Risk Prediction Dashboard",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for healthcare styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        background: linear-gradient(90deg, #1f77b4, #2ca02c);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1.5rem;
        border-radius: 0.8rem;
        border-left: 5px solid #1f77b4;
        margin: 0.5rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .risk-critical { border-left-color: #dc3545 !important; background-color: #fff5f5 !important; }
    .risk-high { border-left-color: #fd7e14 !important; background-color: #fff8f0 !important; }
    .risk-moderate { border-left-color: #ffc107 !important; background-color: #fffdf0 !important; }
    .risk-low { border-left-color: #28a745 !important; background-color: #f8fff8 !important; }
    
    .feature-card {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #e9ecef;
        margin: 0.5rem 0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    }
    
    .clinical-section {
        background-color: #f8f9fa;
        padding: 1.5rem;
        border-radius: 0.8rem;
        margin: 1rem 0;
        border-left: 4px solid #17a2b8;
    }
    
    .stExpander > div:first-child {
        background-color: #e9ecef;
    }
    
    .recommendation-high {
        background-color: #fff5f5;
        border-left: 4px solid #dc3545;
        padding: 0.5rem;
        margin: 0.25rem 0;
        border-radius: 0.25rem;
    }
    
    .recommendation-moderate {
        background-color: #fffdf0;
        border-left: 4px solid #ffc107;
        padding: 0.5rem;
        margin: 0.25rem 0;
        border-radius: 0.25rem;
    }
    
    .recommendation-routine {
        background-color: #f8fff8;
        border-left: 4px solid #28a745;
        padding: 0.5rem;
        margin: 0.25rem 0;
        border-radius: 0.25rem;
    }
</style>
""", unsafe_allow_html=True)

# API Configuration
BASE_URL = "http://localhost:8000"

def call_api(endpoint, files=None, params=None):
    """Call FastAPI backend with error handling"""
    try:
        if files:
            response = requests.post(f"{BASE_URL}/{endpoint}", files=files, params=params, timeout=300)
        else:
            response = requests.get(f"{BASE_URL}/{endpoint}", params=params, timeout=30)
        
        if response.status_code == 200:
            return response.json(), None
        else:
            return None, f"API Error {response.status_code}: {response.text}"
    except requests.exceptions.ConnectionError:
        return None, "❌ Cannot connect to FastAPI server. Please ensure it's running on localhost:8000"
    except requests.exceptions.Timeout:
        return None, "⏰ Request timed out. Please try again."
    except Exception as e:
        return None, f"❌ Error: {str(e)}"

def create_risk_gauge(risk_score, title="Risk Score"):
    """Create an animated risk gauge chart"""
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=risk_score,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': f"<b>{title}</b><br><span style='font-size:0.8em;color:gray'>Percentage (%)</span>"},
        delta={'reference': 64, 'increasing': {'color': "red"}, 'decreasing': {'color': "green"}},
        gauge={
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': "darkblue", 'thickness': 0.3},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 30], 'color': '#d4edda'},
                {'range': [30, 50], 'color': '#fff3cd'},
                {'range': [50, 70], 'color': '#f8d7da'},
                {'range': [70, 100], 'color': '#f5c6cb'}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 70
            }
        }
    ))
    
    fig.update_layout(
        height=350,
        font={'color': "darkblue", 'family': "Arial"},
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=40, b=20)
    )
    return fig

def create_time_horizon_chart(time_horizons):
    """Create animated time horizon risk progression chart"""
    if not time_horizons:
        return None
    
    periods = []
    risks = []
    colors = []
    
    for key, value in time_horizons.items():
        if value is not None:
            period_name = key.replace('_', '-').title()
            periods.append(period_name)
            risks.append(value*100)
            
            # Color coding based on risk level
            if value > 0.7:
                colors.append('#dc3545')  # Critical - Red
            elif value > 0.63:
                colors.append('#fd7e14')  # High - Orange
            elif value > 0.3:
                colors.append('#ffc107')  # Moderate - Yellow
            else:
                colors.append('#28a745')  # Low - Green
    
    fig = px.bar(
        x=periods,
        y=risks,
        title="📅 Risk Progression Over Time Horizons",
        labels={'x': 'Time Period', 'y': 'Risk Percentage (%)'},
        color=risks,
        color_continuous_scale=['green', 'yellow', 'orange', 'red'],
        text=risks
    )
    
    fig.update_traces(
        texttemplate='%{text:.1f}%',
        textposition='outside',
        marker_line_color='rgb(8,48,107)',
        marker_line_width=1.5
    )
    
    fig.update_layout(
        height=400,
        showlegend=False,
        xaxis_tickangle=-45,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )
    
    return fig

def create_lime_features_chart(lime_explanation):
    """Create comprehensive LIME features importance chart"""
    if isinstance(lime_explanation, dict) and 'top_features' in lime_explanation:
        features = lime_explanation['top_features']
    else:
        return None
    
    if not features:
        return None
    
    # Process features
    feature_names = []
    feature_weights = []
    colors = []
    hover_texts = []
    
    for feature, weight in features[:10]:  # Top 10 features
        # Truncate long feature names
        display_name = feature[:40] + "..." if len(feature) > 40 else feature
        feature_names.append(display_name)
        feature_weights.append(weight)
        
        # Color coding
        if weight > 0:
            colors.append('rgba(220, 53, 69, 0.8)')  # Red for risk increase
        else:
            colors.append('rgba(40, 167, 69, 0.8)')  # Green for risk decrease
        
        # Hover text
        direction = "increases" if weight > 0 else "decreases"
        impact = "High" if abs(weight) > 0.02 else "Moderate" if abs(weight) > 0.01 else "Low"
        hover_texts.append(f"{feature}<br>Impact: {impact}<br>{direction.title()} risk by {abs(weight):.4f}")
    
    fig = go.Figure(go.Bar(
        x=feature_weights,
        y=feature_names,
        orientation='h',
        marker=dict(color=colors, line=dict(color='rgba(50, 50, 50, 0.8)', width=1)),
        hovertemplate='%{customdata}<extra></extra>',
        customdata=hover_texts,
        text=[f'{w:.4f}' for w in feature_weights],
        textposition='outside'
    ))
    
    fig.update_layout(
        title="🔍 LIME Feature Importance Analysis",
        xaxis_title="Impact on Risk Score",
        yaxis_title="Clinical Features",
        height=600,
        yaxis={'categoryorder': 'total ascending'},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(size=11)
    )
    
    # Add vertical line at x=0
    fig.add_vline(x=0, line_dash="dash", line_color="black", opacity=0.5)
    
    return fig

def display_patient_profile(processed_features):
    """Display comprehensive patient clinical profile"""
    st.markdown("### 🔬 Patient Clinical Profile")
    
    # Create columns for organized display
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("#### 👤 Demographics")
        age = processed_features.get('age', 'N/A')
        sex = 'Male' if processed_features.get('sex') == 0 else 'Female' if processed_features.get('sex') == 1 else 'Unknown'
        st.metric("Age", f"{age} years" if age != 'N/A' else 'N/A')
        st.metric("Sex", sex)
    
    with col2:
        st.markdown("#### 📊 Physical Metrics")
        bmi = processed_features.get('bmi', 'N/A')
        if bmi != 'N/A':
            try:
                bmi_val = float(bmi)
                if bmi_val > 30:
                    bmi_cat = 'Obese'
                    bmi_color = 'red'
                elif bmi_val > 25:
                    bmi_cat = 'Overweight'
                    bmi_color = 'orange'
                elif bmi_val > 18.5:
                    bmi_cat = 'Normal'
                    bmi_color = 'green'
                else:
                    bmi_cat = 'Underweight'
                    bmi_color = 'orange'
                st.metric("BMI", f"{bmi:.1f}", help=f"Category: {bmi_cat}")
            except:
                st.metric("BMI", str(bmi))
        else:
            st.metric("BMI", "N/A")
        
        # Weight information
        weight = processed_features.get('weight_last', 'N/A')
        if weight != 'N/A':
            st.metric("Recent Weight", f"{weight:.1f} kg")
    
    with col3:
        st.markdown("#### 🩺 Vital Signs")
        sbp = processed_features.get('systolic_bp_last', 'N/A')
        if sbp != 'N/A':
            try:
                sbp_val = float(sbp)
                if sbp_val > 180:
                    bp_status = "Crisis"
                    bp_color = 'red'
                elif sbp_val > 160:
                    bp_status = "Stage 2 HTN"
                    bp_color = 'red'
                elif sbp_val > 140:
                    bp_status = "Stage 1 HTN"
                    bp_color = 'orange'
                elif sbp_val > 130:
                    bp_status = "Elevated"
                    bp_color = 'yellow'
                else:
                    bp_status = "Normal"
                    bp_color = 'green'
                st.metric("Systolic BP", f"{sbp:.0f} mmHg", help=f"Status: {bp_status}")
            except:
                st.metric("Systolic BP", f"{sbp} mmHg")
        else:
            st.metric("Systolic BP", "N/A")
        
        hr = processed_features.get('heart_rate_last', 'N/A')
        if hr != 'N/A':
            st.metric("Heart Rate", f"{hr:.0f} bpm")
    
    with col4:
        st.markdown("#### 🏥 Lab Values")
        egfr = processed_features.get('egfr_mean', 'N/A')
        if egfr != 'N/A':
            try:
                egfr_val = float(egfr)
                if egfr_val < 15:
                    kidney_status = "Stage 5 CKD"
                elif egfr_val < 30:
                    kidney_status = "Stage 4 CKD"
                elif egfr_val < 45:
                    kidney_status = "Stage 3b CKD"
                elif egfr_val < 60:
                    kidney_status = "Stage 3a CKD"
                elif egfr_val < 90:
                    kidney_status = "Stage 2 CKD"
                else:
                    kidney_status = "Normal"
                st.metric("Average eGFR", f"{egfr:.1f}", help=f"Status: {kidney_status}")
            except:
                st.metric("Average eGFR", str(egfr))
        
        hba1c = processed_features.get('hba1c_last', 'N/A')
        if hba1c != 'N/A':
            st.metric("Recent HbA1c", f"{hba1c:.1f}%")
    
    # Comorbidities section
    st.markdown("#### 🏥 Active Comorbidities")
    comorbidities = []
    comorbidity_details = []
    
    if processed_features.get('comorbidity_diabetes') == 1:
        comorbidities.append("🔴 Type 2 Diabetes Mellitus")
        comorbidity_details.append("Requires glucose monitoring and medication management")
    if processed_features.get('comorbidity_chf') == 1:
        comorbidities.append("🔴 Congestive Heart Failure")
        comorbidity_details.append("Requires fluid balance monitoring and cardiac medications")
    if processed_features.get('comorbidity_ckd') == 1:
        comorbidities.append("🔴 Chronic Kidney Disease")
        comorbidity_details.append("Requires nephrology follow-up and medication dose adjustments")
    
    if comorbidities:
        for i, (condition, detail) in enumerate(zip(comorbidities, comorbidity_details)):
            st.markdown(f"**{condition}**")
            st.caption(detail)
    else:
        st.success("✅ No major documented comorbidities")

def display_lime_analysis(lime_explanation, processed_features):
    """Display detailed LIME analysis with clinical interpretations"""
    st.markdown("### 🔍 LIME Feature Analysis")
    
    if isinstance(lime_explanation, dict) and 'top_features' in lime_explanation:
        features = lime_explanation['top_features']
    elif hasattr(lime_explanation, 'as_list'):
        features = lime_explanation.as_list()
    else:
        st.error("❌ LIME explanation format not recognized")
        return
    
    if not features:
        st.warning("⚠️ No LIME features available")
        return
    
    st.markdown("#### 📊 Top Risk Contributing Factors")
    
    # Display each feature with clinical interpretation
    for i, (feature, weight) in enumerate(features[:8], 1):
        impact_magnitude = abs(weight)
        direction = "increases" if weight > 0 else "decreases"
        direction_icon = "⚠️" if weight > 0 else "✅"
        
        # Determine priority level
        if impact_magnitude > 0.02:
            priority = "🔴 HIGH PRIORITY"
            card_class = "risk-high"
        elif impact_magnitude > 0.01:
            priority = "🟡 MODERATE PRIORITY"
            card_class = "risk-moderate"
        else:
            priority = "🟢 LOW PRIORITY"
            card_class = "risk-low"
        
        # Create expandable section for each feature
        with st.expander(f"{i}. {direction_icon} {feature} ({priority})", expanded=i<=3):
            col1, col2 = st.columns([1, 2])
            
            with col1:
                st.metric(
                    "Impact Score",
                    f"{weight:.4f}",
                    delta=f"{direction.title()} risk"
                )
                
                # Impact gauge for this feature
                impact_percentage = min(abs(weight) * 100 / 0.05, 100)  # Normalize to 0.05 max
                fig_mini = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=impact_percentage,
                    title={'text': "Impact Level"},
                    gauge={
                        'axis': {'range': [None, 100]},
                        'bar': {'color': "red" if weight > 0 else "green"},
                        'steps': [
                            {'range': [0, 30], 'color': "lightgray"},
                            {'range': [30, 70], 'color': "yellow"},
                            {'range': [70, 100], 'color': "orange"}
                        ]
                    }
                ))
                fig_mini.update_layout(height=200, margin=dict(l=20, r=20, t=40, b=20))
                st.plotly_chart(fig_mini, use_container_width=True)
            
            with col2:
                # Clinical interpretation (using simplified version for demo)
                st.markdown("**🏥 Clinical Interpretation:**")
                
                # Parse feature for clinical meaning
                if 'egfr' in feature.lower():
                    if '<=' in feature:
                        st.markdown("**Kidney Function Assessment**")
                        st.write("Reduced kidney function increases cardiovascular risk and affects medication clearance.")
                        st.info("💡 **Action**: Monitor kidney function closely and adjust medications for renal clearance.")
                elif 'weight' in feature.lower():
                    st.markdown("**Body Weight/Fluid Status**")
                    st.write("Weight changes may indicate fluid retention or metabolic changes.")
                    st.info("💡 **Action**: Monitor daily weights and assess for fluid overload signs.")
                elif 'systolic_bp' in feature.lower():
                    st.markdown("**Blood Pressure Control**")
                    st.write("Elevated blood pressure significantly increases cardiovascular event risk.")
                    st.info("💡 **Action**: Optimize antihypertensive therapy and monitor home BP readings.")
                elif 'frailty' in feature.lower():
                    st.markdown("**Frailty Assessment**")
                    st.write("Frailty indicates vulnerability and affects treatment tolerance.")
                    st.info("💡 **Action**: Consider comprehensive geriatric assessment and modified treatment goals.")
                elif 'heart_rate' in feature.lower():
                    st.markdown("**Cardiac Rate Assessment**")
                    st.write("Heart rate patterns provide insight into cardiovascular stability.")
                    st.info("💡 **Action**: Monitor for arrhythmias and assess medication effects.")
                elif 'exercise' in feature.lower():
                    st.markdown("**Physical Activity Level**")
                    if weight > 0:
                        st.write("Paradoxical finding - higher exercise associated with increased risk may indicate exercise intolerance.")
                        st.warning("⚠️ **Action**: Evaluate for underlying cardiac limitations or inappropriate exercise intensity.")
                    else:
                        st.write("Regular physical activity provides protective cardiovascular benefits.")
                        st.success("✅ **Action**: Encourage continued appropriate physical activity.")
                else:
                    st.markdown("**General Clinical Parameter**")
                    st.write(f"This parameter contributes {impact_magnitude:.4f} points to the risk assessment.")
                    st.info("💡 **Action**: Correlate with current clinical presentation and optimize as appropriate.")

def display_clinical_recommendations(result):
    """Display comprehensive clinical recommendations"""
    st.markdown("### 💊 Clinical Recommendations")
    
    risk_score = result['risk_prediction']
    lime_explanation = result.get('lime_explanation', {})
    
    if isinstance(lime_explanation, dict) and 'top_features' in lime_explanation:
        features = lime_explanation['top_features']
    else:
        features = []
    
    # Risk-based recommendations
    st.markdown("#### 🚨 Immediate Actions Based on Risk Level")
    
    if risk_score > 0.7:
        st.markdown('<div class="recommendation-high">', unsafe_allow_html=True)
        st.markdown("**🔴 CRITICAL RISK - IMMEDIATE ACTIONS:**")
        st.markdown("""
        - **IMMEDIATE**: Emergency department evaluation or urgent hospital admission consideration
        - **IMMEDIATE**: Notify attending physician and activate rapid response if inpatient  
        - **IMMEDIATE**: Review all medications for appropriateness and drug interactions
        - **IMMEDIATE**: Family/caregiver notification about critical status
        """)
        st.markdown('</div>', unsafe_allow_html=True)
    elif risk_score > 0.5:
        st.markdown('<div class="recommendation-high">', unsafe_allow_html=True)
        st.markdown("**🟠 HIGH RISK - URGENT ACTIONS:**")
        st.markdown("""
        - **URGENT**: Schedule clinical review within 24-48 hours
        - **URGENT**: Consider intensive outpatient monitoring or observation unit
        - **URGENT**: Family/caregiver notification and education about warning signs
        - **URGENT**: Medication reconciliation and optimization
        """)
        st.markdown('</div>', unsafe_allow_html=True)
    elif risk_score > 0.3:
        st.markdown('<div class="recommendation-moderate">', unsafe_allow_html=True)
        st.markdown("**🟡 MODERATE RISK - ENHANCED MONITORING:**")
        st.markdown("""
        - Schedule enhanced follow-up within 1-2 weeks
        - Implement remote monitoring if available
        - Patient education on self-monitoring techniques
        - Review and optimize current treatment plan
        """)
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="recommendation-routine">', unsafe_allow_html=True)
        st.markdown("**🟢 LOW RISK - ROUTINE CARE:**")
        st.markdown("""
        - Continue current management with routine monitoring
        - Standard follow-up as scheduled
        - Preventive care measures and lifestyle counseling
        """)
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Feature-specific recommendations
    st.markdown("#### 🎯 Targeted Interventions Based on Risk Factors")
    
    feature_recs = []
    for feature, weight in features[:5]:
        if abs(weight) > 0.01:  # Only significant features
            feature_lower = feature.lower()
            
            if 'egfr' in feature_lower:
                feature_recs.extend([
                    "🫘 **NEPHROLOGY**: Urgent nephrology consultation for kidney function management",
                    "💊 **MEDICATIONS**: Complete medication reconciliation with renal dosing adjustments",
                    "🧪 **LABS**: Weekly kidney function monitoring (eGFR, creatinine, electrolytes)",
                    "📚 **EDUCATION**: Patient counseling on nephrotoxin avoidance (NSAIDs, contrast)"
                ])
            
            if 'systolic_bp' in feature_lower or 'bp' in feature_lower:
                feature_recs.extend([
                    "🩺 **HYPERTENSION**: Intensify blood pressure management - consider ACE/ARB optimization",
                    "📊 **MONITORING**: Home blood pressure monitoring with target <130/80 mmHg",
                    "🥗 **LIFESTYLE**: Dietary sodium restriction counseling and weight management",
                    "❤️ **CARDIOLOGY**: Consider cardiology consultation if resistant hypertension"
                ])
            
            if 'weight' in feature_lower:
                feature_recs.extend([
                    "⚖️ **FLUID STATUS**: Daily weight monitoring with 2-3 lb change notification threshold",
                    "🫀 **CARDIOLOGY**: Echocardiogram to evaluate cardiac function and filling pressures",
                    "💊 **MEDICATIONS**: Review and optimize diuretic therapy if indicated",
                    "🍎 **NUTRITION**: Registered dietitian consultation for nutritional assessment"
                ])
            
            if 'frailty' in feature_lower:
                feature_recs.extend([
                    "👥 **GERIATRICS**: Comprehensive geriatric assessment including cognitive evaluation",
                    "🏃 **PHYSICAL THERAPY**: Evaluate for fall risk and prescribe appropriate interventions",
                    "🏠 **SOCIAL WORK**: Assess home safety and caregiver support systems",
                    "💬 **GOALS OF CARE**: Discuss treatment preferences and advance directives"
                ])
    
    if feature_recs:
        for rec in feature_recs:
            st.markdown(f"- {rec}")
    else:
        st.info("Continue current management with routine monitoring and reassessment")

def display_monitoring_priorities(result):
    """Display monitoring priorities based on risk assessment"""
    st.markdown("### 📋 Clinical Monitoring Priorities")
    
    risk_score = result['risk_prediction']
    lime_explanation = result.get('lime_explanation', {})
    
    if isinstance(lime_explanation, dict) and 'top_features' in lime_explanation:
        features = lime_explanation['top_features']
    else:
        features = []
    
    # Create tabs for different priority levels
    tab1, tab2, tab3 = st.tabs(["🔴 High Priority", "🟡 Moderate Priority", "🟢 Routine Priority"])
    
    with tab1:
        st.markdown("#### Immediate/Daily Monitoring")
        high_priority = []
        
        if risk_score > 0.5:
            high_priority.extend([
                "📊 **DAILY**: Symptom assessment for clinical deterioration",
                "🩺 **DAILY**: Vital signs monitoring with early warning system activation"
            ])
        
        # Add feature-specific high priority monitoring
        for feature, weight in features[:5]:
            if abs(weight) > 0.02:
                feature_lower = feature.lower()
                if 'egfr' in feature_lower:
                    high_priority.extend([
                        "🧪 **WEEKLY**: Comprehensive metabolic panel (kidney function, electrolytes)",
                        "📈 **MONTHLY**: Urine protein assessment and blood pressure trends"
                    ])
                if 'bp' in feature_lower:
                    high_priority.extend([
                        "🩺 **DAILY**: Blood pressure checks with home monitoring",
                        "💊 **WEEKLY**: Medication adherence verification"
                    ])
                if 'weight' in feature_lower:
                    high_priority.extend([
                        "⚖️ **DAILY**: Weight monitoring with 2-lb change threshold",
                        "🫁 **WEEKLY**: Volume status assessment (edema, JVP, lung sounds)"
                    ])
        
        if high_priority:
            for item in high_priority:
                st.markdown(f"- {item}")
        else:
            st.info("No high-priority monitoring requirements identified")
    
    with tab2:
        st.markdown("#### Weekly/Monthly Monitoring")
        moderate_priority = [
            "💊 **WEEKLY**: Medication adherence and side effect assessment",
            "📊 **MONTHLY**: Functional status assessment (ADLs, mobility)",
            "🧠 **MONTHLY**: Cognitive screening and mood assessment",
            "🩺 **WEEKLY**: Symptom burden assessment with validated tools"
        ]
        
        for item in moderate_priority:
            st.markdown(f"- {item}")
    
    with tab3:
        st.markdown("#### Standard Monitoring")
        routine_priority = [
            "💊 Medication adherence verification at each clinical contact",
            "📅 Annual comprehensive risk factor reassessment",
            "💉 Vaccination status updates and preventive care measures",
            "🏥 Routine laboratory monitoring per standard protocols",
            "👥 Care coordination and communication with specialists"
        ]
        
        for item in routine_priority:
            st.markdown(f"- {item}")

def display_genai_explanation(genai_explanation):
    """Display AI-generated clinical explanation"""
    if not genai_explanation or genai_explanation.get('error'):
        st.warning("🧠 AI Clinical Explanation not available")
        if genai_explanation and genai_explanation.get('error'):
            st.error(f"Error: {genai_explanation['error']}")
        return
    
    st.markdown("### 🧠 AI Clinical Assessment")
    
    # Create tabs for different sections of the AI explanation
    sections = []
    section_names = []
    
    if genai_explanation.get('clinical_assessment'):
        sections.append(genai_explanation['clinical_assessment'])
        section_names.append("🏥 Clinical Assessment")
    
    if genai_explanation.get('feature_analysis'):
        sections.append(genai_explanation['feature_analysis'])
        section_names.append("🔍 Feature Analysis")
    
    if genai_explanation.get('recommendations'):
        sections.append(genai_explanation['recommendations'])
        section_names.append("💊 AI Recommendations")
    
    if genai_explanation.get('clinical_decision_support'):
        sections.append(genai_explanation['clinical_decision_support'])
        section_names.append("⚠️ Decision Support")
    
    if sections:
        tabs = st.tabs(section_names)
        for tab, section in zip(tabs, sections):
            with tab:
                st.markdown(section)
    
    # Display specific action items if available
    col1, col2 = st.columns(2)
    
    with col1:
        if genai_explanation.get('immediate_actions'):
            st.markdown("#### 🚨 Immediate Actions")
            for i, action in enumerate(genai_explanation['immediate_actions'], 1):
                st.markdown(f"{i}. {action}")
    
    with col2:
        if genai_explanation.get('red_flags'):
            st.markdown("#### 🚩 Red Flags to Monitor")
            for i, flag in enumerate(genai_explanation['red_flags'], 1):
                st.markdown(f"{i}. {flag}")

def main():
    """Main Streamlit application"""
    # Header
    st.markdown('<h1 class="main-header">🏥 Chronic Care Risk Prediction Dashboard</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.markdown("## 📊 Dashboard Controls")
        st.markdown("---")
        
        # API Status Check
        st.markdown("### 🔌 System Status")
        if st.button("🔍 Check API Status"):
            health_data, error = call_api("health")
            if health_data:
                st.success("✅ API Connected")
                st.json({
                    "Model Status": "Loaded" if health_data['model_loaded'] else "Not Loaded",
                    "LIME Ready": "Yes" if health_data['explainer_ready'] else "No",
                    "GenAI Available": "Yes" if health_data.get('genai_available') else "No",
                    "Expected Features": len(health_data.get('expected_features', []))
                })
            else:
                st.error(f"❌ {error}")
        
        st.markdown("---")
        
        # File Upload
        st.markdown("### 📁 Data Upload")
        uploaded_file = st.file_uploader(
            "Upload Patient Time-Series Data",
            type=['xlsx', 'xls'],
            help="Upload Excel file with patient time-series data for risk assessment"
        )
        
        # Analysis Options
        if uploaded_file:
            st.markdown("### ⚙️ Analysis Options")
            
            # Read file to get patient IDs
            try:
                df = pd.read_excel(uploaded_file)
                patient_ids = df['patient_id'].unique().tolist()
                
                analysis_type = st.radio(
                    "📈 Analysis Type",
                    ["Single Patient Analysis", "Batch Analysis"],
                    help="Choose between individual or batch patient analysis"
                )
                
                if analysis_type == "Single Patient Analysis":
                    selected_patient = st.selectbox(
                        "👤 Select Patient ID",
                        options=patient_ids,
                        help="Choose a patient for detailed risk analysis"
                    )
                else:
                    selected_patient = None
                
                include_genai = st.checkbox(
                    "🧠 Include AI Clinical Explanations",
                    value=True,
                    help="Generate detailed clinical explanations using AI"
                )
                
                # Analysis Button
                if st.button("🚀 Run Analysis", type="primary", use_container_width=True):
                    st.session_state['run_analysis'] = True
                    st.session_state['analysis_type'] = analysis_type
                    st.session_state['selected_patient'] = selected_patient
                    st.session_state['include_genai'] = include_genai
                    st.session_state['uploaded_file'] = uploaded_file
            
            except Exception as e:
                st.error(f"Error reading file: {str(e)}")
    
    # Main Content Area
    if 'run_analysis' in st.session_state and st.session_state['run_analysis']:
        
        # Prepare file for API call
        files = {
            'file': (
                st.session_state['uploaded_file'].name,
                st.session_state['uploaded_file'].getvalue(),
                'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
            )
        }
        
        if st.session_state['analysis_type'] == "Single Patient Analysis":
            # Single Patient Analysis
            st.markdown("## 👤 Single Patient Comprehensive Analysis")
            
            with st.spinner("🔄 Analyzing patient data... This may take a few minutes."):
                params = {
                    'patient_id': st.session_state['selected_patient'],
                    'include_genai': st.session_state['include_genai']
                }
                
                result, error = call_api("predict_single", files=files, params=params)
            
            if result:
                # Patient Header
                st.markdown(f"### 📋 Analysis for Patient: **{result['patient_id']}**")
                st.markdown("---")
                
                # Risk Overview Section
                risk_score = result['risk_prediction']
                risk_level = result.get('risk_level', 'Unknown')
                
                # Risk level styling
                if risk_score > 0.7:
                    risk_class = "risk-critical"
                    urgency = "⚡ IMMEDIATE INTERVENTION REQUIRED"
                    timeline = "Emergency evaluation within hours"
                elif risk_score > 0.5:
                    risk_class = "risk-high"
                    urgency = "⚠️ URGENT CLINICAL ATTENTION NEEDED"
                    timeline = "Clinical review within 24-48 hours"
                elif risk_score > 0.3:
                    risk_class = "risk-moderate"
                    urgency = "📋 ENHANCED MONITORING RECOMMENDED"
                    timeline = "Follow-up within 1-2 weeks"
                else:
                    risk_class = "risk-low"
                    urgency = "✅ ROUTINE CARE APPROPRIATE"
                    timeline = "Standard follow-up schedule"
                
                # Risk Summary Cards
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.markdown(f'''
                    <div class="metric-card {risk_class}">
                        <h2 style="margin: 0; font-size: 2.5rem;">{risk_score*100:.3f}</h2>
                        <p style="margin: 0; font-size: 1.2rem;">Risk Score</p>
                    </div>
                    ''', unsafe_allow_html=True)
                
                with col2:
                    st.markdown(f'''
                    <div class="metric-card {risk_class}">
                        <h3 style="margin: 0;">Moderate</h3>
                        <p style="margin: 0;">Risk Level</p>
                    </div>
                    ''', unsafe_allow_html=True)
                
                with col3:
                    st.markdown(f'''
                    <div class="metric-card {risk_class}">
                        <h3 style="margin: 0;">{urgency}</h3>
                        <p style="margin: 0;">Clinical Priority</p>
                        <p style="margin: 5px 0 0 0; font-size: 0.9em; color: #666;">{timeline}</p>
                    </div>
                    ''', unsafe_allow_html=True)
                
                # Charts Section
                st.markdown("---")
                st.markdown("## 📊 Risk Visualization")
                
                chart_col1, chart_col2 = st.columns(2)
                
                with chart_col1:
                    # Risk gauge
                    gauge_fig = create_risk_gauge(risk_score*100)
                    st.plotly_chart(gauge_fig, use_container_width=True)
                
                with chart_col2:
                    # Time horizon chart
                    time_horizons = result.get('time_horizons', {})
                    if time_horizons:
                        time_fig = create_time_horizon_chart(time_horizons)
                        if time_fig:
                            st.plotly_chart(time_fig, use_container_width=True)
                    else:
                        st.info("⏰ Time horizon data not available")
                
                # LIME Analysis
                st.markdown("---")
                lime_fig = create_lime_features_chart(result.get('lime_explanation', {}))
                if lime_fig:
                    st.plotly_chart(lime_fig, use_container_width=True)
                
                # Detailed Sections
                st.markdown("---")
                
                # Patient Profile
                if 'processed_features' in result:
                    display_patient_profile(result['processed_features'])
                
                st.markdown("---")
                
                # Detailed LIME Analysis
                display_lime_analysis(result.get('lime_explanation', {}), result.get('processed_features', {}))
                
                st.markdown("---")
                
                # Clinical Recommendations
                display_clinical_recommendations(result)
                
                st.markdown("---")
                
                # Monitoring Priorities
                display_monitoring_priorities(result)
                
                st.markdown("---")
                
                # AI Clinical Explanation
                if st.session_state['include_genai'] and 'genai_explanation' in result:
                    display_genai_explanation(result['genai_explanation'])
                
                # Summary Section
                st.markdown("---")
                st.markdown("## 💡 Clinical Decision Support Summary")
                
                summary_col1, summary_col2, summary_col3, summary_col4 = st.columns(4)
                
                with summary_col1:
                    high_impact_features = len([w for _, w in result.get('lime_explanation', {}).get('top_features', []) if abs(w) > 0.01])
                    st.metric("Primary Risk Drivers", f"{high_impact_features} factors")
                
                with summary_col2:
                    confidence = "High" if 0.3 < risk_score < 0.7 else "Moderate"
                    st.metric("Model Confidence", confidence)
                
                with summary_col3:
                    reassessment_days = 7 if risk_score > 0.5 else 14 if risk_score > 0.3 else 30
                    st.metric("Reassessment Interval", f"{reassessment_days} days")
                
                with summary_col4:
                    contact_urgency = "Immediate" if risk_score > 0.7 else "Urgent" if risk_score > 0.5 else "Routine"
                    st.metric("Contact Urgency", contact_urgency)
                
            else:
                st.error(f"❌ Analysis failed: {error}")
        
        else:
            # Batch Analysis
            st.markdown("## 📊 Batch Risk Analysis")
            
            with st.spinner("🔄 Processing all patients... This may take several minutes."):
                params = {'include_genai': False}  # Disable GenAI for batch to save time
                batch_result, error = call_api("predict", files=files, params=params)
            
            if batch_result and 'results' in batch_result:
                results = batch_result['results']
                successful_results = [r for r in results if 'error' not in r]
                
                # Summary Statistics
                st.markdown("### 📈 Batch Analysis Summary")
                
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Total Patients", len(results))
                
                with col2:
                    st.metric("Successfully Processed", len(successful_results))
                
                with col3:
                    high_risk = sum(1 for r in successful_results if r.get('risk_prediction', 0) > 0.5)
                    st.metric("High Risk Patients", high_risk)
                
                with col4:
                    if successful_results:
                        avg_risk = sum(r.get('risk_prediction', 0) for r in successful_results) / len(successful_results)
                        st.metric("Average Risk Score", f"{avg_risk:.3f}")
                
                # Risk Distribution Chart
                if successful_results:
                    st.markdown("### 📊 Risk Score Distribution")
                    risk_scores = [r.get('risk_prediction', 0) for r in successful_results]
                    patient_ids = [r.get('patient_id', 'Unknown') for r in successful_results]
                    
                    fig = px.histogram(
                        x=risk_scores,
                        nbins=20,
                        title="Patient Risk Score Distribution",
                        labels={'x': 'Risk Score', 'y': 'Number of Patients'},
                        color_discrete_sequence=['#1f77b4']
                    )
                    fig.update_layout(height=400)
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Scatter plot of risk scores
                    st.markdown("### 📈 Patient Risk Overview")
                    fig2 = px.scatter(
                        x=range(len(risk_scores)),
                        y=risk_scores,
                        hover_name=patient_ids,
                        title="Individual Patient Risk Scores",
                        labels={'x': 'Patient Index', 'y': 'Risk Score'},
                        color=risk_scores,
                        color_continuous_scale=['green', 'yellow', 'orange', 'red']
                    )
                    fig2.add_hline(y=0.5, line_dash="dash", line_color="red", annotation_text="High Risk Threshold")
                    fig2.update_layout(height=400)
                    st.plotly_chart(fig2, use_container_width=True)
                    
                    # Patient Results Table
                    st.markdown("### 📋 Detailed Patient Results")
                    
                    table_data = []
                    for r in successful_results:
                        risk_score = r.get('risk_prediction', 0)
                        if risk_score > 0.7:
                            risk_level = "🔴 Critical"
                            priority = "Immediate"
                        elif risk_score > 0.63:
                            risk_level = "🟠 High"
                            priority = "Urgent"
                        elif risk_score > 0.3:
                            risk_level = "🟡 Moderate"
                            priority = "Enhanced"
                        else:
                            risk_level = "🟢 Low"
                            priority = "Routine"
                        
                        table_data.append({
                            'Patient ID': r.get('patient_id', 'Unknown'),
                            'Risk Score': f"{risk_score:.3f}",
                            'Risk Level': "Moderate",
                            'Priority': priority,
                            'Follow-up': "24-48 hrs" if risk_score > 0.63 else "1-2 weeks" if risk_score > 0.3 else "Routine"
                        })
                    
                    df_results = pd.DataFrame(table_data)
                    
                    # Add filtering options
                    col1, col2 = st.columns(2)
                    with col1:
                        risk_filter = st.selectbox(
                            "Filter by Risk Level",
                            ["All", "🔴 Critical", "🟠 High", "🟡 Moderate", "🟢 Low"]
                        )
                    
                    with col2:
                        sort_by = st.selectbox(
                            "Sort by",
                            ["Risk Score (Descending)", "Risk Score (Ascending)", "Patient ID"]
                        )
                    
                    # Apply filters
                    if risk_filter != "All":
                        df_results = df_results[df_results['Risk Level'] == risk_filter]
                    
                    if sort_by == "Risk Score (Descending)":
                        df_results = df_results.sort_values('Risk Score', ascending=False)
                    elif sort_by == "Risk Score (Ascending)":
                        df_results = df_results.sort_values('Risk Score', ascending=True)
                    else:
                        df_results = df_results.sort_values('Patient ID')
                    
                    st.dataframe(
                        df_results,
                        use_container_width=True,
                        height=400
                    )
                    
                    # Download button for results
                    csv = df_results.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Results as CSV",
                        data=csv,
                        file_name=f"chronic_care_risk_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv"
                    )
            
            else:
                st.error(f"❌ Batch analysis failed: {error}")
    
    else:
        # Welcome Screen
        st.markdown("## 🏥 Welcome to the Chronic Care Risk Prediction Dashboard")
        st.markdown("---")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown("""
            ### 🎯 System Overview
            
            This comprehensive dashboard provides **AI-powered risk assessment** for chronic care patients using:
            
            - 🤖 **Machine Learning Risk Prediction** - Advanced survival analysis models
            - 🔍 **LIME Explainable AI** - Detailed feature importance analysis  
            - 🧠 **GenAI Clinical Explanations** - Natural language clinical insights
            - 📊 **Interactive Visualizations** - Real-time risk assessment charts
            - 💊 **Clinical Decision Support** - Evidence-based recommendations
            - 📋 **Monitoring Priorities** - Structured care protocols
            
            ### 📋 How to Use
            
            1. **Upload Data**: Use the sidebar to upload patient time-series data (Excel format)
            2. **Select Analysis**: Choose single patient or batch analysis
            3. **Configure Options**: Enable AI explanations if desired
            4. **Run Analysis**: Click the analysis button to generate predictions
            5. **Review Results**: Explore comprehensive risk assessments and recommendations
            
            ### 🔬 Clinical Features Analyzed
            
            - Vital signs trends (BP, HR, Weight)
            - Laboratory values (eGFR, HbA1c)
            - Comorbidity status (Diabetes, CHF, CKD)
            - Functional assessments (Frailty index, Exercise capacity)
            - Medication adherence patterns
            - Symptom burden scores
            """)
        
        with col2:
            st.markdown("### 📊 System Capabilities")
            st.success("✅ Time-series data processing")
            st.success("✅ Survival analysis modeling")
            st.success("✅ LIME explanations")
            st.success("✅ Clinical interpretations")
            st.success("✅ Risk stratification")
            st.success("✅ Monitoring protocols")
            st.success("✅ Batch processing")
            st.success("✅ Interactive visualizations")
            
            st.markdown("### 🔗 System Requirements")
            st.info("🔌 FastAPI server on localhost:8000")
            st.info("📁 Excel files with time-series data")
            st.info("🧠 GenAI service (optional)")
            
            # System status indicator
            st.markdown("---")
            if st.button("🔍 Test System Connection"):
                with st.spinner("Checking system status..."):
                    health_data, error = call_api("health")
                    if health_data:
                        st.success("✅ System ready for analysis!")
                        st.balloons()
                    else:
                        st.error(f"❌ System not ready: {error}")

if __name__ == "__main__":
    main()
