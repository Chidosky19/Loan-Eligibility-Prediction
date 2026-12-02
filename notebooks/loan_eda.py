import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
data = pd.read_csv("data/train_u6lujuX_CVtuZ9i.csv")

# Set chart style
sns.set_theme(style="whitegrid")

# Create a folder for charts
import os
os.makedirs("reports/", exist_ok=True)

# 1. Loan approval distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=data, x="Loan_Status")
plt.title("Loan Approval Distribution")
plt.xlabel("Loan Status")
plt.ylabel("Number of Applicants")
plt.savefig("reports/loan_approval_distribution.png")
plt.show()

# 2. Education and loan approval
plt.figure(figsize=(7, 5))
sns.countplot(data=data, x="Education", hue="Loan_Status")
plt.title("Education vs Loan Approval")
plt.savefig("reports/education_vs_approval.png")
plt.show()

# 3. Property area and loan approval
plt.figure(figsize=(7, 5))
sns.countplot(data=data, x="Property_Area", hue="Loan_Status")
plt.title("Property Area vs Loan Approval")
plt.savefig("reports/property_area_vs_approval.png")
plt.show()

# 4. Applicant income distribution
plt.figure(figsize=(7, 5))
sns.histplot(data=data, x="ApplicantIncome", bins=30, kde=True)
plt.title("Applicant Income Distribution")
plt.savefig("reports/applicant_income_distribution.png")
plt.show()

print("All visualizations created successfully!")