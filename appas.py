# -*- coding: utf-8 -*-
"""
Created on Thu May  7 07:10:04 2026

@author: zemzami ayoub
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, recall_score, f1_score, roc_auc_score, roc_curve, auc, PrecisionRecallDisplay

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Insurance Risk AI", page_icon="🛡️", layout="wide")

# --- CUSTOM CSS ---
st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stButton>button { width: 100%; border-radius: 5px; height: 3em; background-color: #007bff; color: white; }
    </style>
    """, unsafe_allow_html=True)

# --- HEADER ---
st.title("🛡️ Automated Underwriting: Predictive Risk Analysis")
st.markdown("""
This application uses a **Random Forest Classifier** to assess the risk of insurance claims based on customer profiles.
*Developed for the Assurance Claims Analysis Project.*
""")

# --- STEP 1: LOAD & TRAIN (CACHED) ---
@st.cache_resource
def train_model():
    # Load data
    df = pd.read_csv('C:/Users/dell/Desktop/my projcet/assurance_clim/21_workshop_data.csv')
    
    # Preprocessing (Matching your notebook logic)
    data_final = pd.get_dummies(df.drop(columns=['id']), drop_first=True)
    
    # Define Target and Features
    # Note: 'claim_no_claim' is the target column in your notebook
    X = data_final.drop(columns=['claim_no_claim'])
    y = data_final['claim_no_claim']
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)
    
    # Fit model with balanced weights
    model = RandomForestClassifier(n_estimators=100, random_state=1, class_weight='balanced')
    model.fit(X_train, y_train)
    
    return model, X_test, y_test, X.columns

model, X_test, y_test, feature_names = train_model()

# --- STEP 2: SIDEBAR - REAL-TIME UNDERWRITING ---
st.sidebar.header("📝 New Applicant Entry")
st.sidebar.markdown("Enter details for a new policyholder to calculate risk.")

def get_user_input():
    gender = st.sidebar.selectbox("Gender", ["male", "female"])
    age = st.sidebar.selectbox("Age Bracket", ["18-30", "31-50", "50+"])
    bmi = st.sidebar.selectbox("BMI Category", ["normal", "under_weight", "over_weight", "obese"])
    prev_claim = st.sidebar.checkbox("Has Previous Claim History?", value=False)
    
    # Transform input to model-ready dataframe
    data = {
        'previous_claim': 1 if prev_claim else 0,
        'gender_male': 1 if gender == 'male' else 0,
        'bmi_obese': 1 if bmi == 'obese' else 0,
        'bmi_over_weight': 1 if bmi == 'over_weight' else 0,
        'bmi_under_weight': 1 if bmi == 'under_weight' else 0,
        'age_bracket_31-50': 1 if age == '31-50' else 0,
        'age_bracket_50+': 1 if age == '50+' else 0
    }
    return pd.DataFrame(data, index=[0])

input_df = get_user_input()

# --- STEP 3: PREDICTION SECTION ---
st.subheader("🔍 Individual Risk Assessment")
col1, col2 = st.columns([1, 2])

with col1:
    # We want probability of "Claim". 
    # In your notebook, 'claim_no_claim' is 0 for claim, 1 for no claim.
    probs = model.predict_proba(input_df)[0]
    claim_prob = probs[0] # Index 0 is the '0' label (Claim)
    
    st.metric(label="Calculated Claim Probability", value=f"{claim_prob:.1%}")
    
    if claim_prob > 0.5:
        st.error("⚠️ HIGH RISK: Further Underwriting Required")
    else:
        st.success("✅ LOW RISK: Eligible for Auto-Approval")

with col2:
    st.write("**Profile Overview:**")
    st.dataframe(input_df, hide_index=True)

st.divider()

# --- STEP 4: PROJECT EVALUATION TABS ---
st.subheader("📊 Model Performance & Insights")
tab1, tab2, tab3 = st.tabs(["Feature Importance", "Evaluation Curves", "Project Summary"])

with tab1:
    st.markdown("### Which factors drive risk the most?")
    importances = pd.Series(model.feature_importances_, index=feature_names).sort_values()
    fig, ax = plt.subplots()
    importances.plot(kind='barh', color='#3498db', ax=ax)
    plt.title("Key Predictors of Insurance Claims")
    st.pyplot(fig)

with tab2:
    col_a, col_b = st.columns(2)
    with col_a:
        st.write("**ROC Curve**")
        # Probability for the 'Claim' class (0)
        test_probs = model.predict_proba(X_test)[:, 0]
        fpr, tpr, _ = roc_curve(y_test, test_probs, pos_label=0)
        roc_auc = auc(fpr, tpr)
        
        fig_roc, ax_roc = plt.subplots()
        ax_roc.plot(fpr, tpr, label=f'AUC = {roc_auc:.2f}')
        ax_roc.plot([0, 1], '--', color='gray')
        plt.legend()
        st.pyplot(fig_roc)
        
    with col_b:
        st.write("**Precision-Recall Curve**")
        fig_pr, ax_pr = plt.subplots()
        PrecisionRecallDisplay.from_estimator(model, X_test, y_test, ax=ax_pr, color='#e67e22')
        st.pyplot(fig_pr)

with tab3:
    st.markdown("""
    ### Final Project Conclusions
    - **Methodology:** Transitioned from a standard Random Forest to a **Balanced Random Forest** to prioritize risk detection (Recall) over raw Accuracy.
    - **Findings:** Previous claim history and BMI categories were identified as the primary risk drivers.
    - **Value:** This tool demonstrates how machine learning can automate the underwriting process while maintaining high sensitivity to potential losses.
    """)