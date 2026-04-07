import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import shap
import numpy as np

# ---------------- LOAD ----------------
model = joblib.load('attrition_model.pkl')
columns = joblib.load('columns.pkl')

st.set_page_config(page_title="Attrition Risk Analyzer", layout="centered")

st.title("🧑‍💼 Employee Attrition Risk Analyzer")
st.markdown("### AI-powered HR decision dashboard")

st.markdown("---")

# ---------------- INPUTS ----------------
st.subheader("📋 Employee Details")

col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", 18, 60, 30)
    income = st.slider("Monthly Income", 1000, 200000, 30000)
    years_company = st.slider("Years at Company", 0, 40, 5)
    total_years = st.slider("Total Working Years", 0, 40, 10)

with col2:
    distance = st.slider("Distance From Home", 0, 50, 10)
    job_level = st.selectbox("Job Level", [1, 2, 3, 4, 5])
    overtime = st.selectbox("Overtime", ["Yes", "No"])
    travel = st.selectbox("Business Travel", ["Travel_Rarely", "Travel_Frequently"])

st.markdown("---")

# ---------------- BUILD INPUT FUNCTION ----------------
def build_input(age, income, years_company, total_years, distance, job_level, overtime, travel):
    input_dict = dict.fromkeys(columns, 0)

    input_dict['Age'] = age
    input_dict['MonthlyIncome'] = income
    input_dict['YearsAtCompany'] = years_company
    input_dict['TotalWorkingYears'] = total_years
    input_dict['DistanceFromHome'] = distance
    input_dict['JobLevel'] = job_level

    if overtime == "Yes":
        input_dict['OverTime_Yes'] = 1

    if travel == "Travel_Rarely":
        input_dict['BusinessTravel_Travel_Rarely'] = 1
    else:
        input_dict['BusinessTravel_Travel_Frequently'] = 1

    return pd.DataFrame([input_dict])

# ---------------- PREDICT ----------------
if st.button("🔍 Analyze Risk"):

    input_df = build_input(age, income, years_company, total_years, distance, job_level, overtime, travel)

    pred = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0][1]

    # ---------------- RESULT ----------------
    st.subheader("📊 Attrition Risk Result")

    if prob < 0.3:
        st.success(f"🟢 Low Risk ({round(prob*100,1)}%)")
    elif prob < 0.7:
        st.warning(f"🟡 Medium Risk ({round(prob*100,1)}%)")
    else:
        st.error(f"🔴 High Risk ({round(prob*100,1)}%)")

    st.markdown("---")

    # ---------------- FEATURE IMPORTANCE ----------------
    st.subheader("📈 Feature Importance")

    try:
        importances = model.feature_importances_
        indices = np.argsort(importances)[-10:]

        fig, ax = plt.subplots()
        ax.barh(range(len(indices)), importances[indices])
        ax.set_yticks(range(len(indices)))
        ax.set_yticklabels([columns[i] for i in indices])

        st.pyplot(fig)
    except:
        st.write("Feature importance not available for this model.")

    st.markdown("---")

    # ---------------- SHAP EXPLAINABILITY ----------------
    st.subheader("🧠 Why this prediction? (SHAP)")

    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(input_df)

        fig_shap = plt.figure()
        shap.force_plot(explainer.expected_value[1], shap_values[1], input_df, matplotlib=True, show=False)
        st.pyplot(fig_shap)
    except:
        st.write("SHAP explanation not supported for this model type.")

    st.markdown("---")

# ---------------- EMPLOYEE COMPARISON ----------------
st.subheader("⚖️ Compare Two Employees")

if st.button("Compare"):

    emp1 = build_input(age, income, years_company, total_years, distance, job_level, overtime, travel)

    # Slight variation for comparison
    emp2 = emp1.copy()
    emp2['MonthlyIncome'] *= 1.2

    prob1 = model.predict_proba(emp1)[0][1]
    prob2 = model.predict_proba(emp2)[0][1]

    df_compare = pd.DataFrame({
        "Employee": ["Original", "Modified (+20% Income)"],
        "Attrition Risk": [prob1, prob2]
    })

    st.bar_chart(df_compare.set_index("Employee"))

    st.info("Compare how changes in features affect attrition risk.")

st.caption("⚡ Advanced HR Analytics Dashboard")