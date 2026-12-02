# LOAN ELIGIBILITY PREDICTION SYSTEM

## 1. Introduction

Loan eligibility prediction is a machine learning project that predicts whether a loan application is likely to be approved or rejected based on information provided by an applicant.

Banks and financial institutions receive many loan applications. Machine learning can help analyze applicant information and identify patterns in historical loan approval decisions.

The aim of this project is to develop a machine learning system that predicts loan eligibility using classification algorithms.

## 2. Project Objectives

The objectives of this project are:

- To explore and understand a loan prediction dataset.
- To clean the dataset and handle missing values.
- To perform exploratory data analysis (EDA).
- To visualize important patterns in the dataset.
- To train different machine learning classification models.
- To evaluate and compare model performance.
- To develop a web application for making loan eligibility predictions.

## 3. Dataset Description

The dataset used for this project is the Loan Prediction Problem dataset obtained from Kaggle.

The training dataset contains 614 records and 13 columns.

Important features include:

- Gender
- Married
- Dependents
- Education
- Self_Employed
- ApplicantIncome
- CoapplicantIncome
- LoanAmount
- Loan_Amount_Term
- Credit_History
- Property_Area

The target variable is Loan_Status.

- Y represents an approved loan.
- N represents a rejected loan.

## 4. Data Preprocessing

Data preprocessing was performed to prepare the dataset for machine learning.

The following steps were carried out:

1. Loaded the dataset using Pandas.
2. Removed the Loan_ID column because it is an identifier rather than a useful prediction feature.
3. Identified missing values.
4. Filled missing numerical values using the median.
5. Filled missing categorical values using the most frequent value.
6. Converted categorical variables into numerical representations using One-Hot Encoding.
7. Standardized numerical features using StandardScaler.
8. Separated the dataset into training and testing sets.

The dataset was divided into 80% training data and 20% testing data.

## 5. Exploratory Data Analysis

Exploratory Data Analysis was performed to understand the distribution of the dataset and identify relationships between applicant information and loan approval.

Four visualizations were created:

### 5.1 Loan Approval Distribution

This chart shows the number of approved and rejected loan applications.

The dataset contains:
- 422 approved applications.
- 192 rejected applications.

This indicates that approved applications are more common in the dataset.

### 5.2 Education vs Loan Approval

This visualization compares loan approval outcomes across applicants with different education levels.

### 5.3 Property Area vs Loan Approval

This chart examines loan approval outcomes across urban, semiurban and rural property areas.

### 5.4 Applicant Income Distribution

This histogram shows the distribution of applicant income in the dataset.

The visualizations are saved in the reports folder.

## 6. Machine Learning Algorithms

Three supervised machine learning classification algorithms were implemented and compared.

### 6.1 Logistic Regression

Logistic Regression is a classification algorithm used to predict outcomes belonging to different categories.

It was used to predict whether a loan application would be approved or rejected.

### 6.2 Decision Tree

Decision Tree is a supervised learning algorithm that makes predictions using a series of decision rules.

It was included to compare its performance with Logistic Regression.

### 6.3 Random Forest

Random Forest is an ensemble learning algorithm that combines multiple decision trees to make predictions.

It was also evaluated to determine its predictive performance.

## 7. Model Evaluation

The models were evaluated using the following performance metrics:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

### 7.1 Model Comparison

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 86.18% | 84.00% | 98.82% | 90.81% |
| Decision Tree | 71.54% | 81.25% | 76.47% | 78.79% |
| Random Forest | 83.74% | 84.95% | 92.94% | 88.76% |

### 7.2 Best Performing Model

Logistic Regression achieved the highest accuracy of approximately 86.18% and an F1 score of approximately 90.81%.

Based on these evaluation results, Logistic Regression was selected as the final model.

### 7.3 Confusion Matrix

The confusion matrix for Logistic Regression was:

| | Predicted Rejected | Predicted Approved |
|---|---:|---:|
| Actual Rejected | 22 | 16 |
| Actual Approved | 1 | 84 |

The model correctly classified 22 rejected applications and 84 approved applications.

It incorrectly classified 16 rejected applications as approved and one approved application as rejected.

## 8. Model Deployment

A web application was developed using Streamlit.

The application allows users to enter applicant information, including:

- Gender
- Marital status
- Number of dependents
- Education
- Employment status
- Applicant income
- Co-applicant income
- Loan amount
- Loan repayment term
- Credit history
- Property area

After entering the information, users can click the prediction button to receive a loan eligibility prediction.

The trained machine learning model was saved using Joblib and integrated into the Streamlit application.

## 9. Technologies Used

The following technologies and libraries were used:

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib
- Visual Studio Code

## 10. Conclusion

This project successfully demonstrates how machine learning can be applied to loan eligibility prediction.

Three classification algorithms were implemented and evaluated. Logistic Regression achieved the highest accuracy among the tested models.

A Streamlit web application was also developed to allow users to enter applicant information and obtain predictions.

The project demonstrates the use of data preprocessing, exploratory data analysis, supervised machine learning, model evaluation and deployment.

## 11. Limitations and Future Improvements

Although the project achieved encouraging results, some improvements can be made in the future:

- Use a larger and more diverse dataset.
- Explore additional machine learning algorithms.
- Perform more extensive hyperparameter tuning.
- Improve the web application's design.
- Evaluate the model on additional unseen data.
- Investigate ways to reduce incorrect loan approval predictions.

The model predicts historical loan approval decisions. It does not directly predict whether a borrower will repay a loan.