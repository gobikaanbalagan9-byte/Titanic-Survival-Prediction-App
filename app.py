
import streamlit as st
import pandas as pd
import joblib

FEATURES = ["pclass", "sex", "age", "fare"]

st.set_page_config(
    page_title="Titanic Survival Prediction",
    page_icon="🚢"
)

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

st.title("🚢 Titanic Survival Prediction")
st.write("Predict the survival probability of a Titanic passenger.")

st.subheader("Enter Passenger Details")

pclass = st.selectbox("Ticket Class", [1, 2, 3])

sex = st.radio("Gender", ["Female", "Male"])

age = st.slider("Age", 1, 80, 30)

fare = st.slider("Ticket Fare", 0, 500, 30)

if st.button("Predict Survival"):
    try:
        model = load_model()

        row = pd.DataFrame(
            [[pclass, 1 if sex == "Female" else 0, age, fare]],
            columns=FEATURES
        )

        probability = model.predict_proba(row)[0][1]
        prediction = model.predict(row)[0]

        st.metric(
            "Estimated Survival Probability",
            f"{probability:.1%}"
        )

        if prediction == 1:
            st.success("Prediction: Passenger may have survived!")
        else:
            st.error("Prediction: Passenger may not have survived.")

    except FileNotFoundError:
        st.error("Model file is missing. Please upload model.joblib.")

    except Exception:
        st.error("Unable to make prediction. Please check the inputs.")

st.caption(
    "Educational example using the historical Titanic dataset. "
    "Predictions are not guaranteed."
)
