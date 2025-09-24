import streamlit as st
import numpy as np
import pandas as pd
import joblib

Titanic_model = joblib.load('Titanic_model.pkl')

st.title('Titanic Survival Prediction App')
st.write('This app will predict Titanic Accident Survival Rate')

st.subheader('Survived versus Sex, Age, Class, Fare, Embarked Town')

pclass = st.sidebar.select_slider('select your class between 123', options=[1,2,3])
age = st.sidebar.number_input('Age', 0, 100)
sibsp = st.sidebar.select_slider('select between 0 and 1', options=[0,1])
sex_male = st.sidebar.select_slider('sex; 0 female, 1 rep male',options=[0,1])
fare = st.sidebar.number_input('fare')
class_label = st.sidebar.select_slider('select class of 123',options=[1,2,3])
parch = st.sidebar.select_slider('select class of 012',options=[0,1,2])
embarked_Q = st.sidebar.select_slider('select town of 01',options=[0,1], key='embarked_slider_Q')
embarked_S = st.sidebar.select_slider('select town of 01',options=[0,1], key='embarked_slider_S')
embark_town_Queenstown = st.sidebar.select_slider('select town of 01',options=[0,1], key='town_slider_Q')
embark_town_Southampton = st.sidebar.select_slider('select town of 01',options=[0,1], key='town_slider_S')

input = np.array([pclass,age,sibsp,sex_male,fare,class_label,parch,embarked_Q,embarked_S,embark_town_Queenstown,embark_town_Southampton]).reshape(1,-1)

if st.button('Predict'):
    result = Titanic_model.predict(input)[0]
    prediction = {1 :"Survived",0:"Not Survived"}

    st.write(prediction[result])
