import streamlit as st
import pandas as pd
import joblib

model = joblib.load('KNN_hear.pkl')
scaler = joblib.load('heart_scaler.pkl')
expected_columns = joblib.load('columns.pkl')


st.title("Heart Stroke Prediction")
st.markdown('Provide the Following Details')
age = st.slider("Age",18,100,40)
sex = st.selectbox("SEX", ['M', 'F'])
chest_pain = st.selectbox("Chest Pain Type", ['Typical Angina', 'Atypical Angina', 'Non-Anginal Pain', 'Asymptomatic'])
resting_blood_pressure = st.number_input("RestingBlood pressure (mm Hg)",80,200,120)
cholestrol = st.number_input("Cholestrol (mg/dl)",100,600,200)
fasting_blood_pressure = st.selectbox("Fasting Blood Pressure > 120 mg/dL",[0,1])
resting_ecg = st.selectbox("Resting ECG",["Normal", "ST-T wave abnormality", "Left ventricular hypertrophy"])
max_heart_rate = st.slider("Max Heart Rate",60,220,150)
exercise_induced_angina = st.selectbox("Exercise Induced Angina",["Yes","No"])
oldpeak = st.number_input("Oldpeak",0.0,10.0,1.0)
slope = st.selectbox("Slope of the peak exercise ST segment",["Upsloping,","Flat","Downsloping"])

if st.button("Predict"):
    raw_input = {
        'age': age,
        'RestingBP': resting_blood_pressure,
        'Cholesterol': cholestrol,
        'FastingBS': fasting_blood_pressure,
        'MaxHR': max_heart_rate,
        'Oldpeak': oldpeak,
        'Sex' + sex:1,
        'ChestPainType' + chest_pain:1, 
        'RestingECG' + resting_ecg:1,
        'ExerciseAngina' + exercise_induced_angina:1,
        'ST_Slope' + slope:1
    }
    
    imput_df = pd.DataFrame([raw_input])
    for col in expected_columns:
        if col not in imput_df.columns:
            imput_df[col] = 0
    imput_df = imput_df[expected_columns]
    scaled_input = scaler.transform(imput_df)
    prediction = model.predict(scaled_input)
    if prediction[0] == 1: 
        st.error("High Risk of Heart Stroke")
    else:
        st.success("Low Risk of Heart Stroke")
    

