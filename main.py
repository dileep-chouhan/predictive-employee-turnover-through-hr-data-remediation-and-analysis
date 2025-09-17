import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
# --- 1. Synthetic Data Generation ---
np.random.seed(42) # for reproducibility
# Generate synthetic HR data
num_employees = 500
data = {
    'EmployeeID': range(1, num_employees + 1),
    'Age': np.random.randint(20, 65, size=num_employees),
    'Department': np.random.choice(['Sales', 'Marketing', 'Engineering', 'HR', 'Finance'], size=num_employees),
    'YearsExperience': np.random.randint(0, 20, size=num_employees),
    'Salary': np.random.randint(40000, 150000, size=num_employees),
    'SatisfactionScore': np.random.randint(1, 11, size=num_employees), # 1-10 scale
    'PerformanceRating': np.random.randint(1, 6, size=num_employees), # 1-5 scale
    'Turnover': np.random.choice([0, 1], size=num_employees, p=[0.8, 0.2]) # 0: No Turnover, 1: Turnover
}
df = pd.DataFrame(data)
# --- 2. Data Cleaning and Preparation ---
# Handling missing values (simulated here)
df['SatisfactionScore'] = df['SatisfactionScore'].fillna(df['SatisfactionScore'].mean())
# Convert categorical features to numerical using one-hot encoding
df = pd.get_dummies(df, columns=['Department'], prefix=['Dept'])
# Feature Scaling (optional, but good practice)
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
numerical_cols = ['Age', 'YearsExperience', 'Salary', 'SatisfactionScore', 'PerformanceRating']
df[numerical_cols] = scaler.fit_transform(df[numerical_cols])
# --- 3. Analysis ---
# Example: Correlation analysis
correlation_matrix = df.corr()
plt.figure(figsize=(12, 10))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm')
plt.title('Correlation Matrix of HR Data')
plt.savefig('correlation_matrix.png')
print("Plot saved to correlation_matrix.png")
# Example: Turnover rate by department (after one-hot encoding)
turnover_by_department = df.groupby('Turnover')[['Dept_Engineering', 'Dept_Finance', 'Dept_HR', 'Dept_Marketing', 'Dept_Sales']].mean()
print("\nTurnover Rate by Department:\n", turnover_by_department)
# --- 4. Visualization (Example: Satisfaction Score distribution) ---
plt.figure(figsize=(8, 6))
sns.histplot(df['SatisfactionScore'], kde=True)
plt.title('Distribution of Employee Satisfaction Scores')
plt.xlabel('Satisfaction Score')
plt.ylabel('Frequency')
plt.savefig('satisfaction_distribution.png')
print("Plot saved to satisfaction_distribution.png")
# --- 5.  Further analysis and model building would follow here (not included for brevity)---
# This would involve splitting the data into training and testing sets, selecting appropriate
# predictive modeling techniques (e.g., logistic regression, random forest), training the model,
# evaluating its performance, and potentially refining the model based on the evaluation results.