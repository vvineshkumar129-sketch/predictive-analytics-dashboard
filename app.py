import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
import plotly.express as px

st.set_page_config(
    page_title="Predictive Analytics Dashboard",
    layout="wide"
)

st.title("📈 Predictive Analytics Using Historical Data")

uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

if uploaded_file:
    df = pd.read_csv(uploaded_file)
else:
    df = pd.read_csv("data/sales_forecast.csv")

st.subheader("Historical Sales Data")
st.dataframe(df)

df["Month_Number"] = range(1, len(df) + 1)

X = df[["Month_Number"]]
y = df["Sales"]

model = LinearRegression()
model.fit(X, y)

future = pd.DataFrame({
    "Month_Number": range(1, len(df) + 7)
})

predictions = model.predict(future)

forecast_df = pd.DataFrame({
    "Month_Number": future["Month_Number"],
    "Predicted_Sales": predictions
})

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Sales",
    f"{df['Sales'].sum():,.0f}"
)

col2.metric(
    "Average Sales",
    f"{df['Sales'].mean():,.0f}"
)

col3.metric(
    "Next Month Forecast",
    f"{predictions[len(df)]:,.0f}"
)

st.subheader("Sales Forecast")

fig = px.line(
    forecast_df,
    x="Month_Number",
    y="Predicted_Sales",
    title="Predicted Future Sales"
)

st.plotly_chart(fig, use_container_width=True)

st.subheader("Forecast Table")
st.dataframe(forecast_df)