Customer Churn Prediction

1. Project Overview

This project uses Machine Learning to predict customer churn in the telecommunications industry.

Customer churn occurs when customers discontinue their subscriptions or stop using a company's services. Predicting customer churn helps businesses identify customers who may be at risk of leaving and develop effective customer retention strategies.

This project explores customer behaviour, identifies factors associated with customer churn, and develops classification models to predict whether a customer is likely to leave a telecommunications service.

2. Project Objectives

The main objectives of this project are to:

- Analyse customer information and identify patterns associated with customer churn.
- Explore the relationship between customer characteristics, service subscriptions, contract types, payment methods and churn behaviour.
- Prepare and preprocess the dataset for machine learning.
- Develop and compare multiple classification models.
- Apply SMOTE to address class imbalance and examine its effect on model performance.
- Evaluate model performance using accuracy, precision, recall and F1-score.
- Optimise the selected model using GridSearchCV.
- Develop an interactive Streamlit application that allows users to assess customer churn risk.

3. Dataset Description

This project uses the IBM Telco Customer Churn dataset.

The dataset contains 7,043 customer records and 21 original columns, covering customer demographics, subscribed services, account information, payment methods and billing details.

The target variable is "Churn", which indicates whether a customer discontinued the telecommunications service.

Key Dataset Information:

- Dataset source: IBM Telco Customer Churn
- Number of records: 7,043
- Original number of columns: 21
- Target variable: Churn
- Problem type: Binary Classification

The target variable contains two classes:

- Yes: Customer churned.
- No: Customer did not churn.

4. Data Preprocessing

The dataset was inspected and prepared to ensure it was suitable for machine learning.

The following preprocessing steps were carried out:

- Data Inspection: Examined the dataset structure, column types and missing values.
- Data Cleaning: Converted the "TotalCharges" column to numeric format and handled missing values.
- Feature Selection: Removed the "customerID" column because it does not provide useful predictive information.
- Categorical Encoding: Applied One-Hot Encoding to convert categorical variables into numerical features.
- Feature Scaling: Used StandardScaler to standardise numerical features.
- Train-Test Split: Divided the dataset into training and testing sets using stratified sampling.
- Class Imbalance Handling: Applied SMOTE to the training data to address class imbalance between churn and non-churn customers.

These steps prepared the data for model development and evaluation.

5. Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand the distribution of customer churn and identify patterns in customer behaviour.

The analysis included:

- Examining the distribution of churned and non-churned customers.
- Investigating the relationship between customer tenure and churn.
- Analysing monthly charges and total charges across customer groups.
- Exploring churn patterns across contract types and payment methods.
- Examining the relationship between subscribed services and customer churn.
- Using visualisations such as bar charts, histograms, boxplots and correlation analysis to identify patterns and relationships in the data.

The findings from this analysis helped provide a better understanding of customer churn behaviour and informed the subsequent model development process.

6. Machine Learning Models

Four classification algorithms were selected and evaluated for the customer churn prediction task:

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier
4. K-Nearest Neighbors (KNN)

Each algorithm was evaluated both with and without SMOTE to examine the effect of handling class imbalance on model performance.

Logistic Regression was subsequently selected for hyperparameter optimisation using GridSearchCV.

The model comparison focused on identifying an approach that could effectively detect customers likely to churn, with particular attention given to recall.

7. Model Evaluation

The classification models were evaluated using the following performance metrics:

- Accuracy: Measures the proportion of correctly classified predictions.
- Precision: Measures how many customers predicted to churn actually churned.
- Recall: Measures how effectively the model identifies customers who actually churn.
- F1-Score: Provides a balance between precision and recall.

Five-fold cross-validation was also used to examine model performance across different data splits.

Recall received particular attention because identifying as many potential churners as possible was a key objective of this project.

GridSearchCV was used to optimise the Logistic Regression model with SMOTE.

The tuned model achieved the following results on the test dataset:

Metric| Score
Accuracy| 73.67%
Precision| 50.25%
Recall| 79.41%
F1-Score| 61.55%

8. Final Model and Saved Files

Following model comparison and hyperparameter optimisation, the tuned Logistic Regression model with SMOTE was selected as the final model.

The model and its supporting preprocessing files were saved using Joblib for reuse in the Streamlit application.

The following files were saved:

- "customer_churn_model.pkl" – Trained machine learning model.
- "scaler.pkl" – Fitted StandardScaler used for feature scaling.
- "feature_columns.pkl" – Saved feature column names used to maintain consistency during prediction.

These files allow the application to process new customer information and generate churn predictions without retraining the model each time.

9. Streamlit Application

A web application was developed using Streamlit to make the trained machine learning model accessible through an interactive user interface.

The application contains four main sections:

- Home: Introduces the project and its purpose.
- Customer Churn Prediction: Allows users to enter customer information and receive a churn prediction with an estimated churn probability.
- Customer Risk Analysis: Presents general customer risk categories, factors associated with churn, and insights from the model comparison process.
- About the Project: Provides background information about the project, its objectives and the machine learning approach used.

The application loads the saved model and preprocessing files to generate predictions from customer information entered by the user.

10. Technologies and Libraries Used

The following tools and libraries were used in developing this project:

- Python: Main programming language.
- Jupyter Notebook: Data exploration, preprocessing, model development and evaluation.
- Pandas: Data manipulation and analysis.
- NumPy: Numerical computations.
- Matplotlib: Data visualisation.
- Seaborn: Statistical data visualisation.
- Scikit-learn: Machine learning model development, preprocessing and evaluation.
- Imbalanced-learn: Application of SMOTE to address class imbalance.
- Joblib: Saving and loading trained models and preprocessing files.
- Streamlit: Development of the interactive web application.

11. Project Structure

The project is organised into the following folders and files:

Customer_Churn_Prediction/
│
├── data/
│
├── models/
│   ├── customer_churn_model.pkl
│   ├── scaler.pkl
│   └── feature_columns.pkl
│
├── notebook/
│
├── app.py
├── README.md
└── WA_Fn-UseC_-Telco-Customer-Churn.csv

Folder and File Descriptions:

- "data/" – Stores project datasets.
- "models/" – Contains the saved machine learning model and supporting preprocessing files.
- "notebook/" – Contains the Jupyter Notebook used for analysis and model development.
- "app.py" – Contains the Streamlit application code.
- "README.md" – Provides documentation about the project.
- "WA_Fn-UseC_-Telco-Customer-Churn.csv" – The telecommunications customer churn dataset.

12. Installation and Running the Application

Follow these steps to run the project locally.

Step 1: Clone or Download the Repository

Download or clone the project repository to your computer.

Step 2: Install the Required Libraries

Open a terminal in the project directory and run:

pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn joblib streamlit

Step 3: Run the Streamlit Application

In the terminal, run:

streamlit run app.py

Step 4: Open the Application

Streamlit will provide a local URL in the terminal. Open that URL in your web browser to access the Customer Churn Prediction application.

13. Limitations and Future Improvements

Limitations

- The model was trained using the IBM Telco Customer Churn dataset, which may not represent every telecommunications company's customer base.
- Model predictions depend on the quality and accuracy of the information entered.
- The model's performance may be affected when applied to customer data that differs significantly from its training data.
- The model identifies patterns associated with churn but does not establish the causes of individual customer decisions.

Future Improvements

- Test the model with additional telecommunications datasets, including Nigerian customer data where available.
- Explore additional classification algorithms and advanced hyperparameter optimisation techniques.
- Improve model performance through further feature engineering and evaluation.
- Incorporate real-time customer data for more frequent churn predictions.
- Deploy the application online so that users can access it through a web browser without running it locally.
- Explore additional visual analytics to support customer retention decisions.

14. Conclusion

This project demonstrates how machine learning can be applied to customer churn prediction in the telecommunications industry.

Through data exploration, preprocessing, model comparison and hyperparameter optimisation, a Logistic Regression model with SMOTE was selected as the final model.

The model achieved a recall of 79.41%, demonstrating its ability to identify a substantial proportion of customers who actually churned in the test dataset.

The Streamlit application provides an interactive interface for generating customer churn predictions and presenting useful information about customer risk.

Overall, this project provided practical experience in developing an end-to-end machine learning solution, from data preparation to application development.