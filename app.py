import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

st.set_page_config(page_title="Car Price Prediction", page_icon="🚗")

st.title("🚗 Used Car Price Prediction")
st.write("Predict Toyota Corolla used car prices using Linear Regression.")

# Load dataset
df = pd.read_csv("ToyotaCorolla.csv")

features = ['Age', 'KM', 'HP', 'CC', 'Doors', 'Weight']

X = df[features]
y = df['Price']

# Train model
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

# Model evaluation
predictions = model.predict(X_test)

st.subheader("📊 Model Performance")

col1, col2 = st.columns(2)

col1.metric("R² Score", round(r2_score(y_test, predictions), 4))
col2.metric("RMSE", round(mean_squared_error(
    y_test, predictions
) ** 0.5, 2))

# User input
st.subheader("🚘 Enter Car Details")

age = st.number_input("Age (Months)", 1, 300, 45)
km = st.number_input("Kilometers Driven", 0, 500000, 60000)
hp = st.number_input("Horsepower", 50, 300, 110)
cc = st.number_input("Engine Capacity (CC)", 500, 5000, 1600)
doors = st.selectbox("Number of Doors", [2, 3, 4, 5])
weight = st.number_input("Weight (KG)", 500, 3000, 1100)

if st.button("Predict Car Price"):

    new_car = pd.DataFrame({
        'Age': [age],
        'KM': [km],
        'HP': [hp],
        'CC': [cc],
        'Doors': [doors],
        'Weight': [weight]
    })

    price = model.predict(new_car)[0]

    st.success(f"Estimated Car Price: ₹{price:,.2f}")

st.subheader("📁 Dataset Preview")
st.dataframe(df.head(10))
