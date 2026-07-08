import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ------------------------------------------------
# Page Configuration
# ------------------------------------------------

st.set_page_config(
    page_title="Healthcare Fraud Detection",
    page_icon="🏥",
    layout="wide"
)

# ------------------------------------------------
# Title
# ------------------------------------------------

st.title("🏥 Healthcare Provider Fraud Detection System")

st.markdown("""
### Sagility Case Study

This application predicts potentially fraudulent healthcare providers using a Machine Learning model developed from insurance claim records.

---
""")

# ------------------------------------------------
# Sidebar
# ------------------------------------------------

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "🏠 Home",
        "📂 Dataset Overview",
        "📈 EDA",
        "🤖 Model Performance",
        "⭐ Feature Importance",
        "🔍 Fraud Prediction",
        "💡 Business Recommendation",
        "👨 About Developer"
    ]
)
# ======================================================
# DATASET OVERVIEW
# ======================================================

if page == "📂 Dataset Overview":

    st.header("📂 Dataset Overview")

    st.write("""
This project uses four training datasets and four unseen datasets provided
for healthcare fraud detection.

The objective is to identify providers that are potentially fraudulent.
""")

    dataset = pd.DataFrame({

        "Dataset":[
            "Train Labels",
            "Beneficiary",
            "Inpatient Claims",
            "Outpatient Claims",
            "Unseen Providers"
        ],

        "Rows":[
            5410,
            138556,
            40474,
            517737,
            1353
        ],

        "Description":[
            "Fraud Labels",
            "Patient Information",
            "Hospital Admissions",
            "Hospital Visits",
            "Prediction Dataset"
        ]

    })

    st.dataframe(dataset, use_container_width=True)

    st.subheader("Dataset Relationships")

    st.markdown("""
Beneficiary
│
├──────────────┐
│ │
Inpatient Outpatient
│ │
└──────Provider──────┐
│
Train Labels
""")

    st.success("✔ Four datasets were merged using BeneID and Provider.")

# ======================================================
# EDA PAGE
# ======================================================

if page == "📈 EDA":

    st.header("📈 Exploratory Data Analysis")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Training Dataset")

        st.metric("Providers", "5,410")

        st.metric("Beneficiaries", "138,556")

        st.metric("Inpatient Claims", "40,474")

        st.metric("Outpatient Claims", "517,737")

    with col2:

        st.subheader("Fraud Distribution")

        fraud = pd.DataFrame({

            "Class":["Non Fraud","Fraud"],

            "Count":[4908,502]

        })

        st.bar_chart(fraud.set_index("Class"))

    st.divider()

    st.subheader("Missing Values Summary")

    missing = pd.DataFrame({

        "Dataset":[
            "Train",
            "Beneficiary",
            "Inpatient",
            "Outpatient"
        ],

        "Missing Values":[
            0,
            137135,
            278000,
            450000
        ]

    })

    st.dataframe(missing, use_container_width=True)

    st.info(
        "Missing values mainly belong to optional medical information "
        "like physician IDs and procedure codes. They were handled during feature engineering."
    )

# ======================================================
# MODEL PERFORMANCE
# ======================================================

if page == "🤖 Model Performance":

    st.header("🤖 Machine Learning Model Performance")

    st.write("""
The Random Forest Classifier was selected because it performs well on
tabular healthcare datasets and can effectively capture complex relationships.
""")

    st.subheader("Model Used")

    st.success("✅ Random Forest Classifier")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Accuracy", "93.35%")

    with col2:
        st.metric("Precision", "61.98%")

    with col3:
        st.metric("Recall", "74.26%")

    with col4:
        st.metric("F1 Score", "67.76%")

    st.divider()

    st.subheader("Classification Report")

    report = pd.DataFrame({

        "Class":["Non Fraud","Fraud"],

        "Precision":[0.97,0.62],

        "Recall":[0.95,0.74],

        "F1 Score":[0.96,0.68]

    })

    st.dataframe(report, use_container_width=True)

    st.info("""
The model achieves over 93% overall accuracy while maintaining good fraud recall,
making it suitable for identifying suspicious healthcare providers.
""")
    
# ======================================================
# FEATURE IMPORTANCE
# ======================================================

if page == "⭐ Feature Importance":

    st.header("⭐ Top Important Features")

    feature_df = pd.DataFrame({

        "Feature":[
            "Max_LengthOfStay",
            "Total_Inpatient_Reimbursement",
            "Total_Outpatient_Claims",
            "Total_Outpatient_Reimbursement",
            "Alive_Beneficiaries",
            "Unique_Outpatient_Beneficiaries",
            "Unique_Beneficiaries",
            "Total_Inpatient_Claims",
            "Total_Beneficiaries",
            "Total_Inpatient_Beneficiaries",
            "Avg_Outpatient_Reimbursement",
            "Avg_LengthOfStay",
            "Avg_Inpatient_Reimbursement",
            "Avg_Chronic_Disease",
            "Avg_Age"
        ],

        "Importance":[
            0.156,
            0.102,
            0.089,
            0.084,
            0.061,
            0.060,
            0.056,
            0.054,
            0.051,
            0.048,
            0.047,
            0.038,
            0.035,
            0.026,
            0.021
        ]

    })

    st.bar_chart(
        feature_df.set_index("Feature")
    )

    st.success("""
The model relies heavily on hospital stay duration,
reimbursement amounts and claim volume when identifying
potentially fraudulent providers.
""")
    
# ======================================================
# FRAUD PREDICTION
# ======================================================

if page == "🔍 Fraud Prediction":

    st.header("🔍 Fraud Prediction Results")

    prediction = pd.read_csv("notebooks/Sagility_Fraud_Prediction.csv")

    total = len(prediction)

    fraud = (prediction["PotentialFraud"]=="Yes").sum()

    nonfraud = (prediction["PotentialFraud"]=="No").sum()

    c1,c2,c3 = st.columns(3)

    with c1:
        st.metric("Total Providers", total)

    with c2:
        st.metric("Fraud Providers", fraud)

    with c3:
        st.metric("Non Fraud Providers", nonfraud)

    st.divider()

    st.subheader("Prediction Results")

    st.dataframe(prediction,use_container_width=True)

    csv = prediction.to_csv(index=False).encode()

    st.download_button(
        "📥 Download Prediction CSV",
        csv,
        "Sagility_Fraud_Prediction.csv",
        "text/csv"
    )

# ======================================================
# BUSINESS RECOMMENDATION
# ======================================================

if page == "💡 Business Recommendation":

    st.header("💡 Business Recommendations")

    st.success("""
✔ Monitor providers with unusually long hospital stays.

✔ Investigate providers with extremely high reimbursement claims.

✔ Track providers having unusually large numbers of claims.

✔ Perform periodic fraud audits.

✔ Use Machine Learning models continuously for fraud monitoring.

✔ Combine predictive analytics with manual investigation for better fraud detection.
""")
    
# ======================================================
# ABOUT
# ======================================================

if page == "👨 About Developer":

    st.header("👨 About Developer")

    st.write("""
### Ullas Y R

**Education**

Bachelor of Engineering (Computer Science)

Post Graduate Program in Data Science with Generative AI

---

### Skills

• Python

• SQL

• Machine Learning

• Data Science

• Streamlit

• Generative AI

• LangChain

• RAG

---

This application was developed as part of the Sagility Healthcare Fraud Detection Case Study.
""")
    
st.markdown("---")

st.caption(
    "Healthcare Provider Fraud Detection | Developed by Ullas Y R"
)
