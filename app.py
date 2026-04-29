import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
import plotly.express as px

# Page configuration
st.set_page_config(page_title="Burnout Early Detection", layout="wide")
st.title("Early Burnout Detection for College Students")
st.markdown("**Project by:** Kanoa Kakihara & Chris Gruytch")

# ====================== Load Model & Data ======================
@st.cache_resource
def load_model_and_preprocessor():
    model = tf.keras.models.load_model('burnout_model.keras')
    preprocessor = joblib.load('preprocessor.pkl')
    return model, preprocessor

model, preprocessor = load_model_and_preprocessor()

@st.cache_data
def load_dataset():
    return pd.read_csv('data/student_lifestyle_100k.csv')

df = load_dataset()

# ====================== Tabs ======================
tab1, tab2, tab3 = st.tabs(["📊 EDA", "🎛️ Predict Risk", "📋 Model Info"])

# ====================== EDA Tab ======================
with tab1:
    st.header("Exploratory Data Analysis")
    st.markdown("Understanding patterns in student lifestyle and burnout risk.")

    col1, col2 = st.columns(2)
    
    with col1:
        fig1 = px.histogram(df, x='Study_Hours', color='Depression',
                           title="Study Hours Distribution by Burnout Status",
                           barmode='overlay', opacity=0.75)
        st.plotly_chart(fig1, use_container_width=True)
    
    with col2:
        fig2 = px.box(df, x='Depression', y='Sleep_Duration',
                     title="Sleep Duration by Burnout Status")
        st.plotly_chart(fig2, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        fig3 = px.box(df, x='Depression', y='CGPA',
                     title="CGPA by Burnout Status")
        st.plotly_chart(fig3, use_container_width=True)
    
    with col4:
        fig4 = px.histogram(df, x='Stress_Level', color='Depression',
                           title="Stress Level Distribution by Burnout",
                           barmode='group')
        st.plotly_chart(fig4, use_container_width=True)

# ====================== Predict Risk Tab ======================
with tab2:
    st.header("🎛️ Predict Burnout Risk")
    st.markdown("Adjust the sliders to simulate a student's lifestyle and see the predicted risk.")

    col1, col2 = st.columns(2)
    
    with col1:
        age = st.slider("Age", 18, 30, 21)
        gender = st.selectbox("Gender", ["Male", "Female"])
        department = st.selectbox("Department", 
                                  ["Engineering", "Science", "Arts", "Business", "Other"])
        cgpa = st.slider("CGPA", 0.0, 4.0, 3.2, 0.1)
        sleep = st.slider("Sleep Duration (hours)", 3.0, 10.0, 6.5, 0.1)
        
    with col2:
        study_hours = st.slider("Daily Study Hours", 0.0, 15.0, 6.0, 0.5)
        social_media = st.slider("Social Media Hours", 0.0, 10.0, 2.0, 0.5)
        physical = st.slider("Physical Activity (minutes/day)", 0, 300, 60)
        stress = st.slider("Stress Level (1-10)", 1, 10, 5)
    
    threshold = st.slider(
        "Prediction Threshold (lower = more sensitive / higher recall)",
        min_value=0.10, max_value=0.90, value=0.35, step=0.05
    )
    
    if st.button("Calculate Burnout Risk", type="primary"):
        # Prepare input
        input_data = {
            'Age': age,
            'Gender': gender,
            'Department': department,
            'CGPA': cgpa,
            'Sleep_Duration': sleep,
            'Study_Hours': study_hours,
            'Social_Media_Hours': social_media,
            'Physical_Activity': physical,
            'Stress_Level': stress
        }
        
        input_df = pd.DataFrame([input_data])
        
        # Feature engineering, must match the training
        input_df['study_sleep_ratio'] = input_df['Study_Hours'] / (input_df['Sleep_Duration'] + 1e-5)
        input_df['total_load'] = input_df['Study_Hours'] + input_df['Social_Media_Hours']
        input_df['activity_per_study'] = input_df['Physical_Activity'] / (input_df['Study_Hours'] + 1e-5)
        
        # Predicting
        X_input = preprocessor.transform(input_df)
        prob = model.predict(X_input, verbose=0)[0][0]
        
        prediction = 1 if prob > threshold else 0
        
        # Display results
        if prediction == 1:
            st.error("🔴 HIGH RISK - Take a break!")
            st.warning("Consider resting, talking to a counselor, or reducing your study load.")
        else:
            st.success("🟢 Low Risk")
            st.info("Keep up the good habits!")

        prob_value = float(prob)
        st.progress(prob_value, text=f"Burnout Probability: **{prob_value:.1%}**")
        st.caption(f"Raw probability: {prob_value:.4f} | Threshold used: {threshold}")

# ====================== Model Info Tab ======================
with tab3:
    st.header("📋 Model Information")
    st.markdown("""
    **Model:** Multi-Layer Perceptron (MLP)  
    **Dataset:** 100,000 student records (Student Depression & Lifestyle)  
    **Technique:** Feature engineering + Class weighting + Adjustable threshold
    
    The model was trained with class weighting to better detect high-burnout cases. 
    Because early detection is critical, we allow users to lower the decision threshold 
    to increase recall (catch more at-risk students), even if it increases false positives.
    """)
    
    st.info("**Key Insight:** Lowering the threshold makes the system more sensitive — ideal for early intervention.")

st.caption("Early Detection of Burnout in College Students - Built with TensorFlow + Streamlit - 2026")
