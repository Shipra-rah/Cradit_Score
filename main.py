import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from imblearn.over_sampling import SMOTE


st.set_page_config(
    page_title="Credit Scoring Model",
    page_icon="💳",
    layout="centered"
)


st.title("💳 Credit Scoring Model")
st.markdown("Its app tell that Custmer is Honest or Not:")



data = pd.read_csv("Credit_Card.csv")

X = data.drop(["ID", "default.payment.next.month"], axis=1)
y = data["default.payment.next.month"]

# -----------------------------
# Data Balancing (SMOTE)
# -----------------------------
sm = SMOTE(random_state=42)
X_res, y_res = sm.fit_resample(X, y)


X_train, X_test, y_train, y_test = train_test_split(
    X_res, y_res, test_size=0.2, random_state=42
)


model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)



y_pred = model.predict(X_test)
accuracy = round(accuracy_score(y_test, y_pred), 2)

st.subheader("📊 Model Performance")
col1, col2 = st.columns(2)
col1.metric("✅ Accuracy", f"{accuracy*100:.2f}%")
col2.metric("📌 Test Samples", len(y_test))

with st.expander("See Classification Report"):
    st.text(classification_report(y_test, y_pred))


st.subheader("🔍 Predict a New Customer's Credit Risk")
st.markdown("Fill the details below and click **Predict**:")

form_data = {}
with st.form("prediction_form"):
    for col in X.columns:
        form_data[col] = st.number_input(
            f"{col}", value=float(X[col].mean())
        )
    submitted = st.form_submit_button("Predict Credit Risk")

if submitted:
    input_df = pd.DataFrame([form_data])
    prediction = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0][prediction]

    if prediction == 1:
        st.error(f"⚠ **Risky Customer** - Default Probability: {prob*100:.2f}%")
    else:
        st.success(f"✅ **Safe Customer** - Default Probability: {prob*100:.2f}%")
