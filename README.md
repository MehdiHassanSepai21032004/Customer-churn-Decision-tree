**Customer Churn Prediction Using Random Forest Classifier**

📌 Project Overview

Customer churn prediction is an important application of machine learning in customer relationship management. It helps businesses identify customers who are likely to discontinue their services.

This project uses a Random Forest Classifier to predict customer churn based on customer information, including tenure, monthly charges, and other service-related attributes.

The model is trained and evaluated using a customer churn dataset. Data preprocessing, exploratory data analysis, model training, prediction, and performance evaluation are performed using Python.

🎯 Objectives

Analyze customer churn patterns using data visualization.

Explore the relationship between customer tenure and monthly charges.

Preprocess categorical and numerical variables.

Build a machine learning classification model using Random Forest.

Predict whether a customer is likely to churn.

Evaluate model performance using accuracy and a confusion matrix.

📂 Project Structure

Customer-Churn-Prediction/
│
├── 02 Customer Churn-Dataset.csv
├── Customer_Churn_Prediction.ipynb
├── README.md
└── requirements.txt

🛠️ Technologies and Libraries Used

Technology

Purpose

Python

Programming language

Pandas

Data manipulation and analysis

Matplotlib

Data visualization

Seaborn

Statistical visualization

Scikit-learn

Machine learning and model evaluation

📊 Exploratory Data Analysis

A scatter plot is created to investigate the relationship between customer tenure and monthly charges, with customer churn represented using different colors.

sns.scatterplot(
    x='tenure',
    y='MonthlyCharges',
    hue='Churn',
    data=dataset
)
plt.show()

This visualization helps identify possible patterns and differences between customers who churn and those who remain.

⚙️ Methodology

1. Importing Libraries and Loading Dataset

The required Python libraries are imported, and the customer churn dataset is loaded using Pandas.

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

dataset = pd.read_csv("02 Customer Churn-Dataset.csv")
dataset.head()

2. Data Visualization

A scatter plot is generated to visualize customer tenure against monthly charges.

3. Feature Selection

The independent variables (X) and dependent variable (y) are separated.

X: Customer-related input features.

y: Churn (target variable).

x = dataset.drop(['Churn'], axis=1)
y = dataset['Churn']

4. Data Preprocessing

Categorical independent variables are converted into numerical format using one-hot encoding. The target variable is converted into numerical labels using LabelEncoder.

x = pd.get_dummies(x)

from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
y = le.fit_transform(y)

5. Splitting the Dataset

The dataset is divided into training and testing subsets.

Training data: 80%

Testing data: 20%

from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.2,
    random_state=42
)

6. Model Development – Random Forest Classifier

A Random Forest Classifier is implemented with 100 decision trees.

from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

y_train = y_train.ravel()
rf.fit(x_train, y_train)

7. Model Evaluation

The model's accuracy is calculated using the test dataset.

rf.score(x_test, y_test) * 100

8. Churn Prediction

The trained model predicts customer churn for the test dataset.

y_pred = rf.predict(x_test)

9. Confusion Matrix

A confusion matrix is generated to evaluate the classification results.

from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(10, 7))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Confusion Matrix - Random Forest Classifier")
plt.show()

📈 Model Performance Evaluation

The following evaluation metrics can be used to assess the classification model:

Accuracy: Percentage of correctly classified customers.

Precision: Proportion of predicted churn cases that are actually churn cases.

Recall: Proportion of actual churn cases correctly identified.

F1-Score: Harmonic mean of precision and recall.

Confusion Matrix: Displays correct and incorrect classification results.

Classification report can also be generated using:

from sklearn.metrics import classification_report

print(classification_report(y_test, y_pred))

📦 Installation and Requirements

Install the required Python libraries:

pip install pandas matplotlib seaborn scikit-learn

Alternatively, create a requirements.txt file:

pandas
matplotlib
seaborn
scikit-learn

▶️ How to Run the Project

Clone this repository:

git clone https://github.com/your-username/Customer-Churn-Prediction.git

Navigate to the project directory:

cd Customer-Churn-Prediction

Install the required libraries:

pip install -r requirements.txt

Place the CSV dataset in the project directory.

Open and run the Jupyter Notebook or Python script.

🔍 Key Findings

This project demonstrates how machine learning can be applied to customer churn prediction.

The Random Forest Classifier learns patterns from customer characteristics and predicts whether a customer is likely to leave a service.

The final model performance can be assessed using accuracy, precision, recall, F1-score, and the confusion matrix.

🚀 Future Improvements

Apply feature selection to identify important churn predictors.

Perform hyperparameter tuning to improve model performance.

Compare Random Forest with Logistic Regression, Decision Tree, XGBoost, and Support Vector Machine.

Handle class imbalance using SMOTE or class weighting where appropriate.

Use ROC curves and AUC scores for additional evaluation.

Develop an interactive customer churn prediction dashboard.
