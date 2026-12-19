import streamlit as st
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import accuracy_score, confusion_matrix


st.set_page_config(
    page_title="Vehicle Maintenance Prediction",
    page_icon="🚗",
    layout="wide"
)



@st.cache_data
def load_data():
    return pd.read_csv("vehicle_maintenance_dataset.csv")

dataset = load_data()




X = dataset.drop(columns=["Vehicle_ID", "Maintenance_Required"])
y = dataset["Maintenance_Required"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=40
)

categorical_columns = [
    "Vehicle_Type",
    "Manufacturer_Category",
    "Fuel_Type"
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_columns
        )
    ],
    remainder="passthrough"
)

# Random Forest Model
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred) * 100

st.header("Vehicle Maintenance Prediction")

st.write("Enter the vehicle information below.")

user_input = {}

col1, col2 = st.columns(2)

with col1:
    for column in X.columns:
        if column in categorical_columns:
            user_input[column] = st.selectbox(
                column,
                options=dataset[column].dropna().unique()
            )

with col2:
    for column in X.columns:
        if column not in categorical_columns:
            user_input[column] = st.number_input(
                column,
                value=float(dataset[column].median())
            )


if st.button("Predict Maintenance", type="primary"):

    input_df = pd.DataFrame([user_input])

    prediction = model.predict(input_df)[0]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("⚠️ Maintenance Required!")
    else:
        st.success("✅ Maintenance Not Required!")

    st.write("Predicted Class:", prediction)