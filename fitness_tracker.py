import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import streamlit as st

# Load Data
def load_data(file_path):
    df = pd.read_csv(file_path)
    return df

# Preprocess the Data
def preprocess_data(df):
    label_encoder = LabelEncoder()
    
    # Encoding categorical variables
    df['workout_type'] = label_encoder.fit_transform(df['workout_type'])
    df['weather_conditions'] = label_encoder.fit_transform(df['weather_conditions'])
    
    # Drop unnecessary columns
    df = df.drop(columns=['user_id', 'id', 'date'])
    
    return df

# Build the Model
def build_model(df):
    X = df.drop('calories_burned', axis=1)  # Features
    y = df['calories_burned']               # Target

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Normalize features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Train a RandomForestClassifier
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)

    # Make predictions
    y_pred = model.predict(X_test)
    
    # Evaluate the model
    accuracy = accuracy_score(y_test, y_pred)
    return model, accuracy, scaler

# Streamlit Web App
def main():
    st.title("Fitness Tracker ML Model")

    # Load and preprocess data
    file_path = 'fitness_tracker_dataset.csv'
    df = load_data(file_path)
    df_processed = preprocess_data(df)

    # Build and evaluate model
    model, accuracy, scaler = build_model(df_processed)
    st.write(f"Model Accuracy: {accuracy * 100:.2f}%")

    st.header("Predict Calories Burned")
    
    # User input for prediction
    steps = st.number_input("Steps", min_value=0, value=df['steps'].mean())
    distance_km = st.number_input("Distance (km)", min_value=0.0, value=df['distance_km'].mean())
    active_minutes = st.number_input("Active Minutes", min_value=0, value=df['active_minutes'].mean())
    sleep_hours = st.number_input("Sleep Hours", min_value=0.0, value=df['sleep_hours'].mean())
    heart_rate_avg = st.number_input("Average Heart Rate", min_value=0, value=df['heart_rate_avg'].mean())
    workout_type = st.selectbox("Workout Type", df['workout_type'].unique().tolist())
    weather_conditions = st.selectbox("Weather Conditions", df['weather_conditions'].unique().tolist())
    
    # Encode categorical input
    workout_type_encoded = {'Running': 2, 'Walking': 1, 'Cycling': 0}[workout_type]
    weather_conditions_encoded = {'Sunny': 2, 'Cloudy': 1, 'Rainy': 0}[weather_conditions]
    
    # Create input array for prediction
    input_data = np.array([[steps, distance_km, active_minutes, sleep_hours, heart_rate_avg, workout_type_encoded, weather_conditions_encoded]])
    
    # Scale input data
    input_data_scaled = scaler.transform(input_data)

    # Make prediction
    if st.button("Predict"):
        prediction = model.predict(input_data_scaled)
        st.write(f"Predicted Calories Burned: {prediction[0]:.2f}")

if __name__ == "__main__":
    main()
