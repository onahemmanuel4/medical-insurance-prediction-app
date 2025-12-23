import streamlit as st
import numpy as np 
import joblib

scaler = joblib.load("Scaler.pkl")

model = joblib.load("model.pkl")

st.title("Medical Insurance Prediction App")

st.divider()

age = st.number_input("Enter your current age", value =18, step = 1)

sex_code = st.number_input("Indicate your gender; for males = 1, while females = 0", value =0, step = 1)

bmi = st.number_input("Enter your Body Mass index", value =15, step = 5)

children = st.number_input("Enter the number of children you have", value =1, step = 1)

smoker_code = st.number_input("If you smoker type '1', if you don't type '0' ", value =0, step = 1)

region_code = st.number_input("northeast': 1, 'northwest':2, 'southeast':3, 'southwest':4", value = 0, step =1)




X = [age,sex_code,bmi,children,smoker_code, region_code ]


st.divider()

predictbutton = st.button("Predict!")

st.divider()

if predictbutton:



    st.balloons()
    X1 = np.array(X)


    

    X_array = scaler.transform([X1])

    prediction = model.predict(X_array)
    preds = np.expm1(prediction)[0]

    #st.write(f"The prediction is {preds:.2f}")
    st.success(f"Predicted Annual Charges: **${preds:,.0f}**")





else:
    "Please use the button for prediction"




#['bed', 'bath', 'house_size']