import pandas as pd
import streamlit as st

@st.cache_data
def load_internal_data(sales_path="data/sales/m5_sales.csv", calendar_path="data/sales/calendar.csv", prices_path="data/sales/sell_prices.csv", nrows=10000):
    sales = pd.read_csv(sales_path, nrows=nrows)
    calendar = pd.read_csv(calendar_path)
    prices = pd.read_csv(prices_path) if prices_path else None
    return sales, calendar, prices
