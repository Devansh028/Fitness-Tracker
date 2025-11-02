from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load the dataset and model
data = pd.read_csv('fitness_tracker_dataset.csv')
model = joblib.load('fitness_model.pkl')

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        # Get user inputs
        steps = int(request.form['steps'])
        active_minutes = int(request.form['active_minutes'])
        distance_km = float(request.form['distance_km'])
        workout_type = request.form['workout_type']
        heart_rate_avg = int(request.form['heart_rate_avg'])

        # Predict calories burned using the ML model
        input_data = [[steps, active_minutes, distance_km]]
        predicted_calories = model.predict(input_data)[0]

        # Filter the dataset based on user input
        filtered_data = data[(data['steps'] >= steps) & (data['workout_type'] == workout_type)]

        # Calculate statistics from the filtered data
        result = {
            'count': len(filtered_data),
            'avg_calories': filtered_data['calories_burned'].mean() if not filtered_data.empty else 0,
            'avg_sleep': filtered_data['sleep_hours'].mean() if not filtered_data.empty else 0,
            'predicted_calories': predicted_calories
        }

        return render_template('result.html', result=result)

    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)
