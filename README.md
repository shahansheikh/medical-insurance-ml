pip install -r requirements.txt
python3 train_model.py
streamlit run app.py

# Medical Insurance Cost Prediction System Using Machine Learning

## Project Overview
The Medical Insurance Cost Prediction System is a machine learning-based web application developed using Python and Streamlit. It estimates individual medical insurance charges based on personal and health-related attributes such as age, sex, BMI, number of children, smoking status, and residential region.

The project compares **Linear Regression**, **Decision Tree Regressor**, and **Random Forest Regressor** models, selecting the best-performing Random Forest pipeline ($R^2 = 0.8987$) to power an interactive real-time prediction app.

## Objectives
- To analyze medical insurance cost patterns using Exploratory Data Analysis (EDA).
- To preprocess demographic and health features using scaling and one-hot encoding.
- To train, compare, and evaluate multiple regression models (Linear Regression, Decision Tree, and Random Forest).
- To deploy a user-friendly Streamlit web application that predicts medical insurance charges from user inputs.

## Dataset Description
- **File:** `insurance.csv` (1,338 records, 7 features)
- **Input Features:** `age`, `sex`, `bmi`, `children`, `smoker`, `region`
- **Target Variable:** `charges` (Individual medical costs billed by health insurance)

## Technologies Used
- Python
- Visual Studio Code
- Pandas & NumPy
- Scikit-learn
- Matplotlib & Seaborn
- Streamlit
- Joblib

## Project Structure
```text
medical-insurance-ml/
├── app.py                   # Streamlit web application
├── train_model.py           # Data preprocessing, EDA, model training & evaluation
├── insurance.csv            # Dataset
├── insurance_model.pkl      # Saved Random Forest model pipeline
├── plots/                   # Generated EDA visualizations
│   ├── 1_charges_distribution.png
│   ├── 2_smoker_vs_charges.png
│   ├── 3_age_vs_charges.png
│   └── 4_correlation_heatmap.png
├── requirements.txt         # Project dependencies
└── README.md                # Project documentation
