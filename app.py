import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
import os

# 1. Page Config
st.set_page_config(page_title="Student Performance AI", layout="wide", page_icon="🎓")

# Custom CSS for styling
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
    }
    .stMetric {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0px 4px 10px rgba(0,0,0,0.05);
    }
    </style>
    """, unsafe_allow_html=True)

# Centered Header
st.markdown("<h1 style='text-align: center; color: #4A90E2;'>🎓 Student Performance Dashboard</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Predict final grades and explore student data trends using Machine Learning</p>", unsafe_allow_html=True)
st.write("---")

# 2. Load Resources
model_path = 'best_student_model.pkl'
data_path = 'student_performance.csv'

if os.path.exists(model_path) and os.path.exists(data_path):
    # Load the Tuned Model & Features
    try:
        saved_payload = joblib.load(model_path)
        model = saved_payload['model']
        features = saved_payload['features']
        
        df = pd.read_csv(data_path)
        df.columns = df.columns.str.strip()

        # 3. INPUT SECTION
        st.subheader("📝 Enter Student Details")
        
        # We exclude the last column (Target) for the input form
        original_features = df.iloc[:, :-1].columns.tolist()
        ui_data = {}

        col1, col2 = st.columns(2)
        
        for i, col in enumerate(original_features):
            target_col = col1 if i % 2 == 0 else col2
            with target_col:
                if df[col].dtype == 'object':
                    options = sorted(df[col].unique().tolist())
                    ui_data[col] = st.selectbox(f"{col}", options)
                else:
                    min_val = float(df[col].min())
                    max_val = float(df[col].max())
                    mean_val = float(df[col].mean())
                    ui_data[col] = st.number_input(f"{col}", value=mean_val, min_value=min_val, max_value=max_val)

        st.write("---")
        
        # 4. PREDICTION BUTTON & RESULT WITH CUSTOM LOGIC
        _, center_col, _ = st.columns([2, 1, 2])
        
        with center_col:
            predict_btn = st.button("🚀 Calculate Result", use_container_width=True)

        if predict_btn:
            # Prepare data for model
            input_df = pd.DataFrame([ui_data])
            input_encoded = pd.get_dummies(input_df).reindex(columns=features, fill_value=0)
            
            # Get model prediction
            prediction = model.predict(input_encoded)[0]
            
            # Extract Math and Reading scores from user input for logic
            # Using .get() with fallbacks for common naming conventions
            m_score = ui_data.get('math score', ui_data.get('Math Score', 0))
            r_score = ui_data.get('reading score', ui_data.get('Reading Score', 0))

            st.markdown("### Prediction Result")
            p_col1, p_col2 = st.columns([1, 2])
            
            with p_col1:
                # SUCCESS: Display result as a percentage
                st.metric(label="Predicted Final Score", value=f"{round(prediction, 2)}%")
            
            with p_col2:
                # Logic: >95 Outstanding (with balloons), >35 Pass, else Fail
                if m_score > 95 and r_score > 95:
                    st.success("### Status: Outstanding 🌟")
                    st.balloons()
                elif m_score > 35 and r_score > 35:
                    st.info("### Status: Pass ✅")
                else:
                    st.error("### Status: Fail ⚠️")

        # 5. VISUALS SECTION
        st.write("---")
        st.subheader("📊 Analytics & Insights")
        viz1, viz2 = st.columns(2)

        with viz1:
            st.markdown("**Feature Importance**")
            if hasattr(model, 'feature_importances_'):
                importance = model.feature_importances_
                feat_df = pd.DataFrame({'Feature': features, 'Importance': importance}).sort_values(by='Importance', ascending=True).tail(10)
                fig1 = px.bar(feat_df, x='Importance', y='Feature', orientation='h', 
                             color='Importance', color_continuous_scale='Blues')
                st.plotly_chart(fig1, use_container_width=True)
            else:
                st.info("Feature importance chart not supported for this model type.")

        with viz2:
            st.markdown("**Grade Distribution in Dataset**")
            target_col_name = df.columns[-1]
            fig2 = px.histogram(df, x=target_col_name, nbins=20, 
                               color_discrete_sequence=['#4A90E2'], marginal="box")
            st.plotly_chart(fig2, use_container_width=True)

    except Exception as e:
        st.error(f"Error: {e}")
else:
    st.error("🚨 Required files ('best_student_model.pkl' or 'student_performance.csv') not found.")