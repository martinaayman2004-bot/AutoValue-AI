# AutoValue AI – Car Price Prediction

## Project Overview

AutoValue AI is a machine learning web application designed to estimate used car prices based on vehicle characteristics. The project combines data analysis, machine learning, and an interactive Streamlit interface.

## Project Objectives

- Analyze used car data and identify important factors affecting car prices.
- Apply data cleaning, preprocessing, and feature engineering.
- Train and compare multiple regression models.
- Evaluate model performance using regression metrics.
- Develop an interactive web application for car price prediction.

## Dataset

**Vehicle Dataset from CarDekho**

Source: https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho

Dataset file: `Car details v3.csv`

| Dataset Information | Value |
|---|---:|
| Original Records | 8,128 |
| Cleaned Records | 6,926 |
| Removed Duplicates | 1,202 |
| Car Brands | 32 |
| Car Models | 207 |
| Input Features | 13 |
| Target Variable | Selling Price |
| Currency | INR |

## Machine Learning Pipeline

1. Data Loading
2. Exploratory Data Analysis
3. Data Cleaning
4. Feature Engineering
5. Data Preprocessing
6. Model Training
7. Cross-Validation
8. Hyperparameter Tuning
9. Model Evaluation
10. Model Export
11. Streamlit Application Development

## Models Used

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- XGBoost Regressor

XGBoost was selected as the final model based on its validation performance.

## Final Model Performance

| Metric | Test Result |
|---|---:|
| R² Score | 0.9080 |
| MAE | 69,120.20 INR |
| RMSE | 142,063.68 INR |
| MAPE | 16.70% |
| Median Absolute Error | 43,890.89 INR |
| Predictions Within 20% Error | 71.72% |

The final model explains approximately 90.8% of the variance in car selling prices on the test dataset.

## Application Features

- Interactive home dashboard
- Used car price prediction
- Brand and model selection
- Downloadable prediction report
- Interactive data visualizations
- Model performance dashboard
- Feature importance analysis
- Project information

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn
- Plotly
- Streamlit
- Joblib
- Kaggle
- GitHub

## Project Structure

```text
AutoValue-AI/
├── .streamlit/
│   └── config.toml
├── data/
│   └── cleaned_car_data.csv
├── saved_model/
│   ├── preprocessor.pkl
│   ├── xgboost_model.json
│   ├── model_config.json
│   ├── dropdown_options.json
│   ├── versions.json
│   ├── feature_importance.csv
│   ├── model_comparison.csv
│   └── test_results.csv
├── app.py
├── car-price-prediction-model.ipynb
├── requirements.txt
├── .gitignore
├── README.md
└── CONTRIBUTIONS.md
```

## How to Run Locally

Python 3.12 is recommended for running the application.

### 1. Open the project directory

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the virtual environment

Windows:

```bash
venv\Scripts\activate
```

Linux or macOS:

```bash
source venv/bin/activate
```

### 4. Install the required dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit application

```bash
python -m streamlit run app.py
```

### 6. Open the application

http://localhost:8501

## Limitations

- The dataset represents historical used car prices in India.
- Predictions are provided in Indian Rupees (INR).
- Predictions may be less accurate for rare or expensive vehicles.
- The model does not account for current market changes.
- Predicted prices are estimates rather than guaranteed selling prices.

## Future Improvements

- Use more recent and larger datasets.
- Improve vehicle brand and model extraction.
- Include additional vehicle condition features.
- Support different countries and currencies.
- Improve prediction performance for luxury vehicles.

## Developer

Martina Ayman

Individual Final Project – Route AI/ML Course

## Live Demo

AutoValue AI is deployed on Streamlit Community Cloud and is publicly accessible.

**Live Application:** [Launch AutoValue AI](https://autovalue-ai-car-price.streamlit.app/)

The application allows users to predict used car prices, explore dataset visualizations, review model performance, and download prediction reports without installing any software.