# Sales Data Analysis and Prediction Using Python

## Project Overview
This repository contains two related projects based on the Superstore sales dataset:

1. **Sales Data Analysis and Visualization** – Data cleaning, business analysis, and visualizations.
2. **Sales Prediction Using Python** – Machine learning models to estimate sales values.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Project 1: Sales Data Analysis and Visualization
- Data cleaning and preprocessing
- Business performance analysis
- Sales and profit analysis
- Visualizations by category, region, segment, and shipping mode

## Project 2: Sales Prediction Using Python
- Feature selection and preprocessing
- Train-test split
- Linear Regression
- Random Forest Regression
- Model evaluation using MAE, RMSE, and R² Score
- Actual vs. predicted sales visualization
- Model performance comparison

### Model Performance

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Linear Regression | 223.75 | 442.20 | 0.221 |
| Random Forest | 180.21 | 486.78 | 0.056 |

## Dataset
Superstore sales dataset containing 9,976 cleaned records.

## How to Run
Install dependencies:

```bash
pip install -r requirements.txt
```

Run the sales analysis:

```bash
python main.py
```

Run the sales prediction:

```bash
python sales_prediction.py
```

## Note
The prediction model estimates transaction-level sales using the available dataset features. It is not a future time-series forecasting model.