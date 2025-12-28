import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression


st.title("Salary Prediction according to Experience.")

data = pd.read_csv("salary.csv")
st.subheader("salary dataset")
st.dataframe(data)

model = LinearRegression()
model.fit(data[["Experience"]],data["Salary"])

experienc = st.number_input("Enter Experience (in years):", 1, 50)
pred = model.predict([[experienc]])

st.subheader("Predicted Salary")
st.write(int(pred[0]))
