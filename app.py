import joblib
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Parkinson's Voice Screening Demo", page_icon="🧠", layout = "wide")

@st.cache_resource
def load_model():
    return joblib.load("pd_model.joblib")

@st.cache_data
def load_data():
    try:
        data = pd.read_csv("parkinsons_data.csv")
    except FileNotFoundError:
        return None, None, None
    x = data.drop(columns=["name", "status"])
    y = data["status"]
    # Same split as the notebook, so these test rows were never seen in training.
    _, x_test, _, y_test = train_test_split(x, y, test_size=0.2, random_state=2)
    return x, x_test, y_test

def label(p):
    return "Parkinson's" if p == 1 else "Healthy"

model = load_model()
features = list(model.feature_names_in_)  # exact names and order used in training
x_all, x_test, y_test = load_data()

st.title("Parkinson's Detection from Voice Measurements")
st.caption(
    "Student project using the UCI Oxford voice dataset and an SVM model. "
    "For learning only, not a medical diagnosis."
)

tab1, tab2, tab3 = st.tabs(["Dataset sample", "Manual input", "Upload CSV"])

# Tab 1: pick an unseen test sample 
with tab1:
    if x_test is None:
        st.info("Put parkinsons_data.csv in the same folder as app.py to use this tab.")
    else:
        n = st.slider("Test sample number", 0, len(x_test) - 1, 0)
        row = x_test.iloc[[n]]
        st.dataframe(row.T.set_axis(["value"], axis=1))
        if st.button("Predict", key="p1"):
            pred = model.predict(row)[0]
            st.subheader(f"Model says: {label(pred)}")
            actual = y_test.iloc[n]
            if pred == actual:
                st.success(f"Correct. Actual label: {label(actual)}")
            else:
                st.error(f"Wrong. Actual label: {label(actual)}")

# Tab 2 type the 22 values(defaults = dataset medians)
with tab2:
    defaults = x_all.median() if x_all is not None else pd.Series(0.0, index=features)
    values = {}
    cols = st.columns(4)
    for i, f in enumerate(features):
        d = float(defaults[f])
        values[f] = cols[i % 4].number_input(
            f, value=d, step=max(abs(d) / 100, 1e-6), format="%.6f"
        )
    if st.button("Predict", key="p2"):
        row = pd.DataFrame([values], columns=features)
        pred = model.predict(row)[0]
        st.subheader(f"Model says: {label(pred)}")

# Tab 3: predict many rows from a CSV
with tab3:
    up = st.file_uploader("CSV containing the 22 voice feature columns", type="csv")
    if up is not None:
        df = pd.read_csv(up)
        missing = [f for f in features if f not in df.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            out = df.copy()
            out["prediction"] = [label(p) for p in model.predict(df[features])]
            st.dataframe(out)
            st.download_button(
                "Download results", out.to_csv(index=False), "predictions.csv"
            )