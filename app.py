import streamlit as st
import pandas as pd
import numpy as np
import joblib
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)
st.markdown("""
<style>
.stApp {
    background-color: #F4F7FB;
    color: #243447;
}

[data-testid="stSidebar"] {
    background-color: #E8EEF7;
    color: #243447;
}

[data-testid="stSidebar"] * {
    color: #243447 !important;
}

h1 {
    color: #17365D;
}
[data-testid="stMetric"] {
    background-color: #E8EEF7;
    border: 1px solid #D5DFEC;
    padding: 16px;
    border-radius: 12px;
}

[data-testid="stMetricLabel"] {
    color: #243447 !important;
}

[data-testid="stMetricValue"] {
    color: #17365D !important;
}
.stButton > button {
    background-color: #17365D;
    color: white !important;
    border-radius: 8px;
    border: none;
    font-weight: bold;
}

.stButton > button:hover {
    background-color: #24558A;
    color: white !important;
}
[data-testid="sWidgetLabel"] {
color: #243447 !important; visibility: visible !important;
}
[data-testid="sWidgetLabel"] p {
color: #243447 !important; opacity: 1 !important; visibility: visible !important;
}
[data-testid="stAlert"] {
    color: #243447 !important;
}

[data-testid="stAlert"] * {
    color: #243447 !important;
}
</style>
""", unsafe_allow_html=True)
model = joblib.load("models/customer_churn_model.pkl")
scaler = joblib.load("models/scaler.pkl")
feature_columns = joblib.load("models/feature_columns.pkl")
st.title("Customer Churn Prediction App")
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Home", "Customer Churn Prediction", "Customer Risk Analysis", "About the Project"])
if page == "Home":
    st.markdown("""
### Welcome to the Customer Churn Prediction App

Use Machine Learning to identify telecommunications customers who may be at risk of leaving their service.
""")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Industry", "Telecommunications")

    with col2:
        st.metric("Project", "Customer Churn")

    with col3:
        st.metric("Technology", "Machine Learning")
    st.markdown("""
    ### About This Application

    This application uses Machine Learning to predict
    customer churn in the telecommunications industry.

    It analyses customer information, including service
    subscriptions, contract types, payment methods and
    monthly charges, to identify customers who may be
    likely to discontinue their services.

    ### Why Is Customer Churn Prediction Important?

    - Helps telecommunications companies identify
      customers at risk of leaving.
    - Supports effective customer retention strategies.
    - Helps improve customer satisfaction.
    - Supports data-driven business decisions.
    """)
elif page == "Customer Churn Prediction":
    st.subheader("Enter Customer Information")
    st.markdown("### Personal Information")
    st.markdown("**Gender**")
    gender = st.selectbox("Gender", ["Female", "Male"], label_visibility="collapsed"
    )
    st.markdown("**Senior Citizen**")
    senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"], label_visibility="collapsed"
    )
    st.markdown("**Has a Partner?**")
    partner = st.selectbox("Has a Partner?", ["No", "Yes"], label_visibility="collapsed"
    )
    st.markdown("**Has Dependents?**")
    dependents = st.selectbox("Has Dependents?", ["No", "Yes"], label_visibility="collapsed"
    )
    st.markdown("### Service Information")
    st.markdown("**Phone Service**")
    phone_service = st.selectbox("Phone Service", ["No", "Yes"], label_visibility="collapsed"
    )
    st.markdown("**Multiple Lines**")
    multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"], label_visibility="collapsed"
    )
    st.markdown("**Internet Service**")
    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"], label_visibility="collapsed"
    )
    st.markdown("**Online Security**")
    online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"], label_visibility="collapsed"
    )
    st.markdown("**Online Backup**")
    online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"], label_visibility="collapsed"
    )
    st.markdown("**Device Protection**")
    device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"], label_visibility="collapsed"
    )
    st.markdown("**Tech Support**")
    tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"], label_visibility="collapsed"
    )
    st.markdown("**Streaming TV**")
    streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"], label_visibility="collapsed"
    )
    st.markdown("**Streaming Movies**")
    streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"], label_visibility="collapsed"
    )
    st.markdown("**Paperless Billing**")
    paperless_billing = st.selectbox("Paperless Billing", ["No", "Yes"], label_visibility="collapsed")
    st.markdown("### Contract and Payment Information")
    st.markdown("**Contract**")
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"], label_visibility="collapsed"
    )
    st.markdown("**Payment Method**")
    payment_method = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"], label_visibility="collapsed"
    )
    st.markdown("### Customer Tenure and Charges")
    st.markdown("**Customer Tenure (Months)**")
    tenure = st.number_input("Customer Tenure (Months)", min_value=0, max_value=72, value=12, label_visibility="collapsed"
    ) 
    st.markdown("**Monthly Charges ($)**")
    monthly_charges = st.number_input("Monthly Charges", min_value=0.0, value=70.0, label_visibility="collapsed"
    )
    st.markdown("**Total Charges ($)**")
    total_charges = st.number_input(
    "Total Charges",
    min_value=0.0,
    value=100.0,
    label_visibility="collapsed"
    )
    if tenure > 0:
        expected_charges = tenure * monthly_charges

        if total_charges > expected_charges * 2:
            st.warning(
            "Please review the Total Charges entered. "
            "They appear unusually high compared with the customer's "
            "tenure and Monthly Charges."
        )
    if st.button("Predict Churn"):
        customer_data = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": 1 if senior_citizen == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "PaperlessBilling": paperless_billing,
        "Contract": contract,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }])
        customer_data = pd.get_dummies(customer_data)

        customer_data = customer_data.reindex(
            columns=feature_columns,
            fill_value=0
        )
        customer_scaled = scaler.transform(customer_data)
        prediction = model.predict(customer_scaled)

        probability = model.predict_proba(customer_scaled)
        st.markdown("### Prediction Result")

        churn_probability = probability[0][1] * 100

        if prediction[0] == 1:
            st.error("High Churn Risk: This customer is likely to leave.")
            st.write("Customer retention action is recommended.")
        else:
            st.success("Low Churn Risk: This customer is unlikely to leave.")
            st.write("Continue providing good customer service.")

        st.metric("Churn Probability", f"{churn_probability:.2f}%")
        st.caption(
        "This percentage represents the model's estimated probability "
        "that the customer will leave the service."
     )

        st.progress(float(probability[0][1]))
elif page == "Customer Risk Analysis":
    st.subheader("Customer Risk Analysis")
    st.write("""
    This section provides insights into customer churn risk,
    highlights important factors associated with customer
    departures, and suggests strategies for improving
    customer retention.
    """)
    st.markdown("### Customer Risk Categories")
    st.caption(
    "These categories provide general guidance. "
    "Individual customer predictions are displayed on the Customer Churn Prediction page."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.success("LOW RISK")
        st.write("Customer is less likely to leave.")

    with col2:
        st.warning("MEDIUM RISK")
        st.write("Customer may need additional attention.")

    with col3:
        st.error("HIGH RISK")
        st.write("Customer may be more likely to leave.")
    st.markdown("### Factors Identified by the Random Forest Model")
    st.caption(
    "These feature importance scores are based on the Random Forest model "
    "evaluated during model comparison. They are not churn probabilities."
)
    importance_data = pd.DataFrame({
        "Feature": [
            "Tenure",
            "Total Charges",
            "Monthly Charges",
            "Two-year Contract",
            "Fiber Optic Internet",
            "Electronic Check"
        ],
        "Importance": [
            0.150685,
            0.140581,
            0.126250,
            0.063465,
            0.047686,
            0.046061
        ]
    })

    st.bar_chart(importance_data, x="Feature", y="Importance")
    st.markdown("### Recommended Customer Retention Strategies")
    st.write("""
    - **Improve Customer Support:** Respond quickly to complaints and service issues.
    - **Encourage Long-Term Contracts:** Offer attractive benefits for customers who choose longer contracts.
    - **Review Pricing:** Provide suitable plans and transparent billing.
    - **Promote Automatic Payments:** Encourage convenient payment methods.
    - **Monitor New Customers:** Pay special attention to customers with short service tenure.
    - **Improve Internet Services:** Address service quality issues, especially for fibre optic customers.
    """)
elif page == "About the Project":
    st.subheader("About the Project")
    st.write("""
    - **Improve Customer Support:** Respond quickly to complaints and service issues.
    - **Encourage Long-Term Contracts:** Offer attractive benefits for customers who choose longer contracts.
    - **Review Pricing:** Provide suitable plans and transparent billing.
    - **Promote Automatic Payments:** Encourage convenient payment methods.
    - **Monitor New Customers:** Pay special attention to customers with short service tenure.
    - **Improve Internet Services:** Address service quality issues, especially for fibre optic customers.
    """)
    st.markdown("### Project Objectives")

    st.write("""
    The main objectives of this project are to:

    - Analyse customer data to understand churn behaviour.
    - Identify factors that influence customer churn.
    - Develop Machine Learning models to predict customer churn.
    - Compare different models using appropriate evaluation metrics.
    - Prioritise recall to identify as many potential churners as possible.
    - Recommend strategies that can help businesses improve customer retention.
    """)
    st.markdown("### Dataset Description")

    st.write("""
    This project uses the IBM Telco Customer Churn dataset.

    The dataset contains 7,043 customer records and 21 original columns.

    It includes information about:
    - Customer demographics.
    - Internet and telephone services.
    - Contract types.
    - Payment methods.
    - Monthly and total charges.
    - Customer tenure.
    - Customer churn status.

    The target variable is Churn, which indicates whether
    a customer has left the service.
    """)
    st.markdown("### Data Cleaning and Preprocessing")

    st.write("""
    The dataset was prepared for Machine Learning through
    the following steps:

    - Checked for missing values.
    - Handled missing values in the TotalCharges column.
    - Converted categorical variables into numerical format
      using One-Hot Encoding.
    - Separated the input features from the target variable.
    - Split the dataset into training and testing sets.
    - Applied feature scaling using StandardScaler.
    - Used SMOTE to address class imbalance in the training data.
    """)
    st.markdown("### Exploratory Data Analysis (EDA)")

    st.write("""
    Exploratory Data Analysis was performed to understand
    customer behaviour and identify patterns associated
    with churn.

    The analysis included:

    - Examining the distribution of customer churn.
    - Analysing customer tenure and monthly charges.
    - Examining total charges.
    - Using boxplots to investigate potential outliers.
    - Analysing correlations between numerical features.
    - Investigating relationships between customer
      characteristics and churn.
    """)
    st.markdown("### Machine Learning Models")

    st.write("""
    Four Machine Learning classification algorithms were
    implemented and compared:

    - Logistic Regression
    - Decision Tree
    - Random Forest
    - K-Nearest Neighbours (KNN)

    The models were evaluated both before and after
    applying SMOTE to address class imbalance.

    Hyperparameter tuning was also performed on
    Logistic Regression using GridSearchCV.
    """)
    st.markdown("### Model Evaluation")

    st.write("""
    Model performance was evaluated using the following metrics:

    - **Accuracy:** Measures the overall proportion of correct predictions.
    - **Precision:** Measures how many predicted churners actually left.
    - **Recall:** Measures how many actual churners were correctly identified.
    - **F1-score:** Balances precision and recall.

    Recall was given particular attention because identifying
    customers who may leave is an important objective of this project.

    Stratified 5-fold cross-validation was also used to assess
    model performance across different data splits.
    """)
    st.markdown("### Technologies and Libraries Used")

    st.write("""
    The following tools and Python libraries were used:

    - **Python:** Programming language.
    - **Pandas:** Data manipulation and analysis.
    - **NumPy:** Numerical computations.
    - **Matplotlib and Seaborn:** Data visualisation.
    - **Scikit-learn:** Machine Learning algorithms and evaluation.
    - **Imbalanced-learn:** SMOTE for handling class imbalance.
    - **Joblib:** Saving and loading trained models.
    - **Streamlit:** Building the interactive web application.
    - **Jupyter Notebook:** Data analysis and model development.
    - **VS Code:** Application development.
    """)