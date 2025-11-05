import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go

# Load the trained model
model = joblib.load(r"C:\Users\syeds\vcodez_folder\vcodez_project\models\credit_model.pkl")

st.title("🏦 Credit Risk Prediction App")
st.write("Fill the details below to check loan approval risk.")

# --- User Inputs ---
age = st.number_input("Age", min_value=18, max_value=100, value=30)

gender = st.selectbox("Gender", ["male", "female"])

# Job dropdown with full labels
job_mapping = {
    "0 - Unskilled Non-Resident": 0,
    "1 - Unskilled Resident": 1,
    "2 - Skilled": 2,
    "3 - Highly Skilled": 3
}
job_label = st.selectbox("Job", list(job_mapping.keys()))
job = job_mapping[job_label]

housing = st.selectbox("Housing", ["own", "free", "rent"])

saving_accounts = st.selectbox("Saving accounts", ["unknown", "little", "moderate", "rich", "quite rich"])

credit_amount = st.number_input("Credit Amount", min_value=100, max_value=100000, value=5000, step=500)

# Duration with slider
duration = st.slider("Loan Duration (months)", min_value=4, max_value=72, value=24, step=1)

purpose = st.selectbox("Purpose", [
    "radio/TV", "education", "furniture/equipment", "car", "business",
    "domestic appliances", "repairs", "vacation/others"
])

credit_history = st.selectbox("Credit History", [0, 1, 2, 3, 4])

# --- Preprocess Input to match training ---
input_data = pd.DataFrame({
    "Credit History": [credit_history],
    "Age": [age],
    "Job": [job],
    "Credit amount": [credit_amount],
    "Duration": [duration],
    "Gender_male": [1 if gender == "male" else 0],
    "Housing_own": [1 if housing == "own" else 0],
    "Housing_rent": [1 if housing == "rent" else 0],
    "Saving accounts_moderate": [1 if saving_accounts == "moderate" else 0],
    "Saving accounts_quite rich": [1 if saving_accounts == "quite rich" else 0],
    "Saving accounts_rich": [1 if saving_accounts == "rich" else 0],
    "Saving accounts_unknown": [1 if saving_accounts == "unknown" else 0],
    "Purpose_car": [1 if purpose == "car" else 0],
    "Purpose_domestic appliances": [1 if purpose == "domestic appliances" else 0],
    "Purpose_education": [1 if purpose == "education" else 0],
    "Purpose_furniture/equipment": [1 if purpose == "furniture/equipment" else 0],
    "Purpose_radio/TV": [1 if purpose == "radio/TV" else 0],
    "Purpose_repairs": [1 if purpose == "repairs" else 0],
    "Purpose_vacation/others": [1 if purpose == "vacation/others" else 0]
})

# --- Prediction Section ---
if st.button("🔮 Predict Risk"):
    prediction = model.predict(input_data)[0]
    probs = model.predict_proba(input_data)[0]
    good_prob = probs[1] * 100
    bad_prob = probs[0] * 100

    # 📋 Show User Input Summary
    st.subheader("📋 Loan Application Summary")
    st.write(f"**Age:** {age}")
    st.write(f"**Gender:** {gender}")
    st.write(f"**Job:** {job_label}")
    st.write(f"**Housing:** {housing}")
    st.write(f"**Saving Accounts:** {saving_accounts}")
    st.write(f"**Credit Amount:** {credit_amount}")
    st.write(f"**Duration:** {duration} months")
    st.write(f"**Purpose:** {purpose}")
    st.write(f"**Credit History:** {credit_history}")

    # 🎯 Gauge Meter for Good Credit Risk %
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=good_prob,
        title={'text': "Good Credit Risk %"},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': "green"},
            'steps': [
                {'range': [0, 40], 'color': "red"},
                {'range': [40, 70], 'color': "yellow"},
                {'range': [70, 100], 'color': "green"}
            ]
        }
    ))
    st.plotly_chart(fig)

    # ✅ Final Decision
    if prediction == 1:
        st.success(f"✅ Final Decision: Good Credit Risk (Loan Approval Likely)")
    else:
        st.error(f"❌ Final Decision: Bad Credit Risk (Loan Approval Unlikely)")
        st.info("💡 Suggestions to improve creditworthiness:")
        st.write("- Maintain a longer and stronger credit history.")
        st.write("- Reduce loan amount or repayment duration.")
        st.write("- Increase savings or checking account balance.")
        st.write("- Aim for stable housing (own instead of rent).")
        st.write("- Improve job category / stability.")
