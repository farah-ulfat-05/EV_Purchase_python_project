# ⚡ EV Purchase Prediction System

### Predicting Electric Vehicle Purchase Behaviour Using Machine Learning and XGBoost

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Classification-orange)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-red)
![Streamlit](https://img.shields.io/badge/Framework-Streamlit-FF4B4B?logo=streamlit)
![Status](https://img.shields.io/badge/Status-Completed-success)

---

## 📌 Table of Contents

- [Project Overview](#-project-overview)
- [Project Objectives](#-project-objectives)
- [Dataset Information](#-dataset-information)
- [Data Preparation](#-data-preparation)
- [Machine Learning Models](#-machine-learning-models)
- [Model Evaluation](#-model-evaluation)
- [Application Features](#-application-features)
- [Feature Importance](#-feature-importance)
- [Technologies Used](#-technologies-used)
- [Project Structure](#-project-structure)
- [Installation and Execution](#-installation-and-execution)
- [Limitations](#-limitations)
- [Future Improvements](#-future-improvements)
- [Conclusion](#-conclusion)

---

## 🚗 Project Overview

The **EV Purchase Prediction System** is a machine learning-based project developed to estimate whether a customer is likely to purchase an Electric Vehicle (EV).

The system analyzes customer demographics, financial information, transportation behaviour, environmental concerns, and charging infrastructure to identify patterns associated with EV purchasing decisions.

Three machine learning algorithms were developed and evaluated:

1. Logistic Regression
2. Random Forest
3. XGBoost

The models were compared using validation ROC AUC, and XGBoost was selected as the final model because it achieved the highest validation score.

The trained model was subsequently integrated into an interactive web application using Streamlit, allowing users to enter customer information and receive an EV purchase prediction with probability estimates.

## 🎯 Project Objectives

The main objectives of this project are:

- Explore and understand customer-related data associated with EV purchasing behaviour.
- Perform data preprocessing and exploratory data analysis.
- Identify important features that may influence EV purchasing decisions.
- Develop and compare multiple machine learning classification algorithms.
- Evaluate model performance using appropriate classification metrics.
- Deploy the selected model through an interactive Streamlit application.

## 📊 Dataset Information

The project uses an Electric Vehicle Purchase dataset obtained through Kaggle.

**Dataset reference:**
[In-depth EDA, Feature Engineering and Selection – Kaggle](https://www.kaggle.com/code/awwalmalhi/in-depth-eda-feature-engineering-and-selection)

The dataset contains customer-related information and a binary target variable named `Will_Buy_EV`.

### Target Variable

| Value | Meaning |
|---|---|
| 0 | No EV Purchase |
| 1 | EV Purchase |

### Input Features

**Numerical Features**

| Feature | Description |
|---|---|
| Age | Customer's age |
| Annual_Income_USD | Annual income in USD |
| Daily_Commute_km | Daily commuting distance |
| Number_of_Cars_Owned | Number of cars owned |
| Charging_Stations_Near_Home | Charging stations near home |
| Charging_Stations_Near_Work | Charging stations near workplace |
| Environmental_Concern_Level | Level of environmental concern |

**Categorical Features**

| Feature | Description |
|---|---|
| Gender | Customer's gender category |
| City_Type | Type of residential area |
| Current_Car_Type | Customer's current vehicle type |
| Home_Charging_Possible | Availability of home charging |
| Subsidy_Available | Availability of EV subsidy |
| Range_Anxiety_Level | Customer's level of range anxiety |

### Dataset Splitting

The dataset used for model development was divided into three subsets:

| Dataset | Number of Records |
|---|---:|
| Training Set | 468,065 |
| Validation Set | 100,300 |
| Testing Set | 100,300 |
| **Total** | **668,665** |

The class distribution was maintained across the three subsets.

## ⚙️ Data Preparation

Data preparation was an important part of the machine learning workflow.

The project included:

- Examination of the dataset and its features.
- Exploratory Data Analysis (EDA).
- Handling missing values.
- Encoding categorical variables.
- Scaling numerical features where required.
- Separating training, validation, and testing data.
- Preparing the data for machine learning algorithms.

The preprocessing steps were incorporated into the model pipeline to ensure consistent processing during prediction.

## 🤖 Machine Learning Models

Three classification algorithms were implemented and evaluated.

### 1. Logistic Regression

Logistic Regression was used as the baseline classification model. It provides a reference for evaluating the performance of more advanced algorithms.

### 2. Random Forest

Random Forest is an ensemble learning algorithm that combines multiple decision trees to improve predictive performance and capture nonlinear relationships.

### 3. XGBoost

Extreme Gradient Boosting (XGBoost) is an optimized gradient boosting algorithm that builds decision trees sequentially to improve prediction performance.

It was selected as the final model based on its validation performance.

### Model Comparison

The algorithms were compared using validation ROC AUC.

| Model | Validation ROC AUC |
|---|---:|
| Logistic Regression | 0.938690 |
| Random Forest | 0.938811 |
| **XGBoost** | **0.941921** |

XGBoost achieved the highest validation ROC AUC and was selected for final evaluation.

## 📈 Model Evaluation

The selected XGBoost model was evaluated on the independent held-out test dataset.

### Final Test Results

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 85.33% |
| Precision | 54.81% |
| Recall | 91.21% |
| F1-Score | 0.6847 |
| ROC AUC | 0.9416 |
| PR AUC | 0.7570 |

### Understanding the Results

- **Accuracy (85.33%):** The model correctly classified approximately 85% of the test observations.
- **Precision (54.81%):** Of the customers predicted to purchase an EV, approximately 55% actually belonged to the EV purchase class.
- **Recall (91.21%):** The model identified approximately 91% of the actual EV purchase cases.
- **F1-Score (0.6847):** Represents the balance between precision and recall.
- **ROC AUC (0.9416):** Indicates strong discrimination between the two target classes.
- **PR AUC (0.7570):** Measures the model's precision-recall performance.

The model achieved particularly high recall, meaning it successfully identified a large proportion of actual EV purchase cases. However, its precision indicates that some predicted purchase cases were false positives.

Therefore, the output should be considered an estimate of purchasing likelihood rather than a guarantee of actual customer behaviour.

## 💻 Application Features

The trained XGBoost model was integrated into an interactive web application developed using Streamlit.

The application allows users to:

- Enter customer demographic information.
- Provide financial and transportation details.
- Specify charging infrastructure availability.
- Select environmental concern and range anxiety levels.
- Generate EV purchase predictions.
- View EV purchase probability.
- View no-purchase probability.
- Explore model performance information.
- Visualize feature importance.

The application provides an accessible interface for interacting with the trained machine learning model without requiring users to write Python code.

## 📊 Feature Importance

Feature importance visualization is included to provide insight into which input variables contribute most to the trained XGBoost model's predictions.

The visualization is available in:

`feature_importance.png`

This helps users better understand the model's behaviour and the relative importance of different input features.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Preprocessing and machine learning |
| XGBoost | Final classification model |
| Streamlit | Interactive web application |
| Joblib | Model serialization |
| Jupyter Notebook | Model development and experimentation |

## 📁 Project Structure

```text
EV_Purchase_python_project/
│
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
│
├── models/
│   ├── best_ev_model.pkl
│   └── model_name.pkl
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   └── 03_model_training.ipynb
│
├── src/
│   └── test_setup.py
│
├── EV_PURCHAGE_VSCODE.ipynb
├── app.py
├── feature_importance.png
├── requirements.txt
├── README.md
└── .gitignore
```

## 🚀 Installation and Execution

Follow these steps to run the project on your local computer.

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the Project Directory

```bash
cd EV_Purchase_python_project
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 5: Install Required Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Streamlit Application

```bash
streamlit run app.py
```

The application will start locally and provide a URL that can be opened in a web browser.

## ⚠️ Limitations

The project has several limitations:

1. **Dataset limitations:** The model's performance depends on the quality and representativeness of the available dataset.
2. **Limited features:** Some real-world purchasing factors may not be represented in the available dataset.
3. **Class imbalance:** The target variable contains more non-purchase observations than purchase observations, which can influence classification performance.
4. **False positive predictions:** The model's precision indicates that some customers predicted to purchase an EV may not actually belong to the purchase class.
5. **Generalization:** Performance on new real-world customer data may differ from the reported test results.

## 🔮 Future Improvements

Potential improvements include:

- Incorporating additional customer and infrastructure-related features.
- Exploring advanced feature engineering techniques.
- Performing further hyperparameter optimization.
- Evaluating additional classification algorithms.
- Improving precision while maintaining strong recall.
- Testing the model on additional real-world datasets.
- Deploying the application through a cloud hosting platform.

## 📝 Conclusion

The EV Purchase Prediction System demonstrates the application of machine learning techniques to estimate customer interest in Electric Vehicles.

Three classification algorithms were developed and compared, with XGBoost achieving the highest validation ROC AUC.

The final model demonstrated strong discrimination on the independent test dataset, achieving 85.33% accuracy and 91.21% recall.

By integrating the trained model with Streamlit, the project provides an interactive platform for generating predictions and exploring the model's performance.

Overall, this project demonstrates a complete machine learning workflow, from data preparation and model development to evaluation and application deployment.

---

**Project Name:** EV Purchase Prediction System
**Final Model:** XGBoost Classifier
**Application Framework:** Streamlit
**Target Variable:** `Will_Buy_EV`

**Dataset Reference:** [Kaggle Notebook](https://www.kaggle.com/code/awwalmalhi/in-depth-eda-feature-engineering-and-selection)
