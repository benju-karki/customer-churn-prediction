# 1. EDA- exploratory data analysis # Kaggle dataset- teleco data
# it means examining and understanding our dataset before building a Machine Learning model.
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
# dataset is our entire dataframe
dataset = pd.read_csv('Telco-Customer-Churn.csv')
print(dataset.head())
# To gain insights into the dataset we first check for missing values and
# understand its structure.
print(dataset.isnull().sum())
# tenure – The number of months a customer has stayed with the company.
print(dataset.describe())
# InternetService – The type of internet service the customer has DSL, Fiber optic or None.
# PaymentMethod– The method the customer uses for payments.
# ANALYSING Churn Distrubution
# Churn – The target variable i.e Yes for customer churned and No for customer stayed.
print(dataset['Churn'].value_counts())
sns.countplot(x='Churn', data=dataset, palette='coolwarm')
plt.title('Churn Distribution')
plt.xlabel('Churn(0= NO, 1=Yes)')
plt.ylabel('Count')
plt.show()

# data cleaning - Handling Missing and Incorrect Values
# 3. a.data preprocessing--Before processing we ensure that all numerical columns contain valid values.
dataset['TotalCharges'] = pd.to_numeric(
    dataset['TotalCharges'], errors='coerce')  # strings to int or numbers
# TotalCharges column to numerical format.
# If any value is not convertible (e.g., empty spaces), it replaces it with NaN.
dataset['TotalCharges'].fillna(dataset['TotalCharges'].median(), inplace=True)
# .fillna(dataset['TotalCharges'].median(), inplace=True) replaces missing values (NaN) with the median of the column to maintain consistency in numerical values.

# 2B. handling categorical Variables--Some features like State, International Plan and Voice Mail Plan are categorical and must be converted into numerical values for model training.
# LabelEncoder() converts categorical values into numerical form. Each unique category is assigned a numeric label.
# The loop iterates through each categorical column and applies fit_transform() to encode categorical variables into numbers.

labelencoder = LabelEncoder()
categorical_cols = ['gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines', 'InternetService',
                    'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV',
                    'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod', 'Churn']
for col in categorical_cols:
    dataset[col] = labelencoder.fit_transform(dataset[col])

# 2c.Feature Selection and Splitting Data]
# --We separate the features (X) and target variable (y) and split the dataset into training and testing sets.
# X = dataset.drop(['customerID', 'Churn'], axis=1) removes the customerID (irrelevant for prediction) and Churn column (target variable).
# y = dataset['Churn'] defines y as the target variable, which we want to predict.
# train_test_split() splits data into 80% training and 20% testing for model evaluation.

X = dataset.drop(['customerID', 'Churn'], axis=1)
y = dataset['Churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0)

# 2D. Feature Scaling
# it's making all your columns speak the same numerical language so that one feature doesn't dominate another just because its numbers are larger.
# It prevents models from being biased toward larger numerical values and improves convergence speed in optimization algorithms like gradient descent
# StandardScaler(): Standardizes data by transforming it to have a mean of 0 and a standard deviation of 1 ensuring all features are on a similar scale.
# fit_transform(X_train): Fits the scaler to the training data and transforms it.
# transform(X_test): Transforms the test data using the same scaling parameters.
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Model Training and Prediction
# --For training our model we use Random Forest Classifier.
# It is an ensemble learning method that combines the results of multiple decision trees to make a final prediction

clf = RandomForestClassifier()
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)

# 4. model accuracy
# To measure model performance we calculate accuracy using the accuracy_score function.

accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.2f}")

# 4a.Confusion Matrix and Performance Metrics
# We evaluate precision, recall and accuracy using a confusion matrix

cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm, display_labels=["No Churn", "Churn"])
disp.plot(cmap="coolwarm")
plt.title('Confusion Matrix')
plt.show()
print(accuracy)
