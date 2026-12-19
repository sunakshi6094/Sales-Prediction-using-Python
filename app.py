
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

# Page configuration
st.set_page_config(
    page_title="Sales Analysis Dashboard",
    page_icon="📊",
    layout="wide"
)

# Load cleaned dataset
df = pd.read_csv("output/cleaned_sales.csv")

# Dashboard title
st.title("📊 Sales Analysis Dashboard")
st.write("Data Analysis and Visualization of Superstore Sales")

st.divider()

# Business Summary
total_sales = df["Sales"].sum()
total_profit = df["Profit"].sum()
total_quantity = df["Quantity"].sum()
average_discount = df["Discount"].mean()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Sales", f"${total_sales:,.2f}")
col2.metric("Total Profit", f"${total_profit:,.2f}")
col3.metric("Total Quantity", f"{total_quantity:,.0f}")
col4.metric("Average Discount", f"{average_discount:.0%}")

st.divider()

# Category-wise Sales
st.subheader("Sales by Category")
category_sales = df.groupby("Category")["Sales"].sum()

fig, ax = plt.subplots()
category_sales.plot(kind="bar", ax=ax)
ax.set_ylabel("Sales")
ax.set_xlabel("Category")
st.pyplot(fig)
plt.close(fig)

# Region-wise Sales
st.subheader("Sales by Region")
region_sales = df.groupby("Region")["Sales"].sum()

fig, ax = plt.subplots()
region_sales.plot(kind="bar", ax=ax)
ax.set_ylabel("Sales")
ax.set_xlabel("Region")
st.pyplot(fig)
plt.close(fig)

# Sub-category Analysis
st.subheader("Sales by Sub-Category")
subcategory_sales = (
    df.groupby("Sub-Category")["Sales"]
    .sum()
    .sort_values(ascending=False)
)

fig, ax = plt.subplots(figsize=(12, 5))
subcategory_sales.plot(kind="bar", ax=ax)
ax.set_ylabel("Sales")
ax.set_xlabel("Sub-Category")
plt.xticks(rotation=45, ha="right")
st.pyplot(fig)
plt.close(fig)

# Data Preview
st.subheader("Dataset Preview")
st.dataframe(df.head(10))

st.success("Dashboard loaded successfully!")
