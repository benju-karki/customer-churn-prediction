# Customer Churn Prediction Using Random Forest

## Project Overview
This project uses machine learning to predict customer churn based on customer account information, service subscriptions, and billing details. It explores customer data, performs data preprocessing, and trains a Random Forest classification model to predict whether a customer is likely to leave the service.

## Dataset
- **Source:** Telco Customer Churn dataset (Kaggle)
- **Records:** 7,043 customers
- **Features:** 20 customer attributes, including tenure, contract type, internet service, payment method, and monthly charges.
- **Target Variable:** `Churn` (Yes/No)

## Technologies Used
- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn

## Project Workflow

### 1. Exploratory Data Analysis (EDA)
- Examined dataset structure, descriptive statistics, and missing values.
- Analyzed the distribution of customers who stayed or left.
- Visualized churn distribution using Seaborn.

### 2. Data Preprocessing
- Converted `TotalCharges` into a numeric format.
- Handled missing values using median imputation.
- Encoded categorical variables using LabelEncoder.
- Separated input features from the target variable.
- Split the dataset into 80% training and 20% testing data.
- Applied StandardScaler to standardize numerical feature values.

### 3. Model Development
- Trained a Random Forest Classifier using Scikit-learn.
- Generated predictions using the test dataset.

### 4. Model Evaluation
- Evaluated model performance using accuracy.
- Generated a confusion matrix to examine correct and incorrect churn predictions.

## Results
The model's performance was evaluated using test accuracy and a confusion matrix. The analysis provides a basic machine learning approach to identifying customer churn patterns.

## How to Run

1. Clone this repository:
   ```bash
   git clone YOUR_REPOSITORY_URL
   ```

2. Navigate to the project directory:
   ```bash
   cd customer-churn-prediction
   ```

3. Install the required libraries:
   ```bash
   pip install -r requirements.txt
   ```

4. Run the Python script:
   ```bash
   python churnanalysis.py
   ```

## Project Structure
```text
customer-churn-prediction/
├── churnanalysis.py
├── Telco-Customer-Churn.csv
├── README.md
└── requirements.txt
```

## Author
Benju Karki  
University of South Dakota
