import streamlit as st
from services.data_loader import load_sales_data
from utils.charts import sales_trend, category_distribution

def show_sales():
    st.header("📊 Sales Overview")

    df = load_sales_data()
    

    st.plotly_chart(sales_trend(df))
    st.plotly_chart(category_distribution(df))

    st.dataframe(df.head())