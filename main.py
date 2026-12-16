
# Project: Data Analysis and Visualization of Sales Data Using Python

# 1. Import Libraries
import pandas as pd
import matplotlib.pyplot as plt

# 2. Load Dataset
df = pd.read_csv("dataset/sample_superstore.csv")

# 3. Display First 5 Records
print("\n----- FIRST 5 RECORDS -----")
print(df.head())

# 4. Dataset Information
print("\n----- DATASET INFORMATION -----")
df.info()

# 5. Dataset Shape
print("\n----- DATASET SHAPE -----")
print(df.shape)

# 6. Column Names
print("\n----- COLUMN NAMES -----")
print(df.columns.tolist())

# 7. Check Missing Values
print("\n----- MISSING VALUES -----")
print(df.isnull().sum())

# 8. Check Duplicate Records
print("\n----- DUPLICATE RECORDS -----")
print(df.duplicated().sum())

# 9. Statistical Summary
print("\n----- STATISTICAL SUMMARY -----")
print(df.describe())

# 10. Remove Duplicate Records
df = df.drop_duplicates()

print("\n----- DATA AFTER CLEANING -----")
print("Total rows:", len(df))
print("Duplicate records:", df.duplicated().sum())

# 11. Save Cleaned Dataset
df.to_csv("output/cleaned_sales.csv", index=False)
print("\nCleaned dataset saved successfully!")


# 12. Sales Analysis by Category
print("\n----- SALES BY CATEGORY -----")
category_sales = df.groupby("Category")["Sales"].sum()
print(category_sales)

category_sales.plot(kind="bar", color="skyblue")
plt.title("Total Sales by Category")
plt.xlabel("Category")
plt.ylabel("Total Sales")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("visualizations/sales_by_category.png")
plt.show()
plt.close()


# 13. Profit Analysis by Category
print("\n----- PROFIT BY CATEGORY -----")
category_profit = df.groupby("Category")["Profit"].sum()
print(category_profit)

category_profit.plot(kind="bar", color="lightgreen")
plt.title("Total Profit by Category")
plt.xlabel("Category")
plt.ylabel("Total Profit")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("visualizations/profit_by_category.png")
plt.show()
plt.close()


# 14. Sales Analysis by Region
print("\n----- SALES BY REGION -----")
region_sales = df.groupby("Region")["Sales"].sum().sort_values(ascending=False)
print(region_sales)

region_sales.plot(kind="bar", color="orange")
plt.title("Total Sales by Region")
plt.xlabel("Region")
plt.ylabel("Total Sales")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("visualizations/sales_by_region.png")
plt.show()
plt.close()


# 15. Sales Analysis by Sub-Category
print("\n----- SALES BY SUB-CATEGORY -----")
subcategory_sales = df.groupby("Sub-Category")["Sales"].sum()
subcategory_sales = subcategory_sales.sort_values(ascending=False)
print(subcategory_sales)

subcategory_sales.plot(kind="bar", figsize=(12, 6), color="plum")
plt.title("Total Sales by Sub-Category")
plt.xlabel("Sub-Category")
plt.ylabel("Total Sales")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig("visualizations/sales_by_subcategory.png")
plt.show()
plt.close()


# 16. Sales Analysis by Customer Segment
print("\n----- SALES BY SEGMENT -----")
segment_sales = df.groupby("Segment")["Sales"].sum()
segment_sales = segment_sales.sort_values(ascending=False)
print(segment_sales)

segment_sales.plot(kind="bar", color="salmon")
plt.title("Total Sales by Customer Segment")
plt.xlabel("Customer Segment")
plt.ylabel("Total Sales")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("visualizations/sales_by_segment.png")
plt.show()
plt.close()


# 17. Sales Analysis by Ship Mode
print("\n----- SALES BY SHIP MODE -----")
shipmode_sales = df.groupby("Ship Mode")["Sales"].sum()
shipmode_sales = shipmode_sales.sort_values(ascending=False)
print(shipmode_sales)

shipmode_sales.plot(kind="bar", color="mediumpurple")
plt.title("Total Sales by Ship Mode")
plt.xlabel("Ship Mode")
plt.ylabel("Total Sales")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("visualizations/sales_by_shipmode.png")
plt.show()
plt.close()


# 18. Overall Business Summary
print("\n----- OVERALL BUSINESS SUMMARY -----")
print("Total Sales:", round(df["Sales"].sum(), 2))
print("Total Profit:", round(df["Profit"].sum(), 2))
print("Total Quantity Sold:", df["Quantity"].sum())
print("Average Discount:", round(df["Discount"].mean(), 2))

print("\n----- PROJECT EXECUTION COMPLETED -----")
