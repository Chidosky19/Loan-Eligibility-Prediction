# 🏦 Loan Eligibility Prediction System

## Project Overview
This project uses supervised machine learning classification algorithms to predict whether a loan application is likely to be approved or rejected based on applicant information.

A web application was developed using Streamlit to allow users to enter applicant details and receive predictions.

## Project Objectives
- Explore and preprocess loan application data.
- Handle missing values.
- Perform exploratory data analysis.
- Train and compare machine learning models.
- Evaluate model performance.
- Deploy a prediction application using Streamlit.

## Dataset
The dataset was obtained from Kaggle's Loan Prediction Problem dataset.

It contains applicant information such as:
- Gender
- Marital status
- Education
- Employment status
- Applicant income
- Loan amount
- Credit history
- Property area

Target variable: `Loan_Status`

- Y = Approved
- N = Rejected

## Machine Learning Models
Three classification algorithms were implemented:

1. Logistic Regression
2. Decision Tree
3. Random Forest

### Model Performance

| Model | Accuracy |
|---|---:|
| Logistic Regression | 86.18% |
| Decision Tree | 71.54% |
| Random Forest | 83.74% |

Logistic Regression achieved the highest accuracy and was selected as the final model.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

## Project Structure

```text
Loan_Eligibility_Prediction/
│
├── data/
├── notebooks/
│   └── loan_eda.py
├── models/
│   └── loan_prediction_model.pkl
├── reports/
│   ├── loan_approval_distribution.png
│   ├── education_vs_approval.png
│   ├── property_area_vs_approval.png
│   ├── applicant_income_distribution.png
│   └── Loan_Eligibility_Project_Report.md
│
├── app.py
├── train.py
├── requirements.txt
└── README.md
```

## How to Run the Project

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the model

```bash
python train.py
```

### 3. Run the Streamlit application

```bash
streamlit run app.py
```

## Results
The Logistic Regression model achieved approximately 86.18% accuracy on the held-out test set.

The application successfully accepts applicant information and produces loan eligibility predictions.

## Conclusion
This project demonstrates how supervised machine learning can be used to analyze historical loan approval decisions and build an interactive prediction system.

**Note:** This model predicts historical loan approval outcomes. It does not directly predict whether a borrower will repay a loan.