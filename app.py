from flask import Flask, render_template, request
import pickle
from preprocess import preprocess_input

app = Flask(__name__)

# Load the trained model
model = pickle.load(open('model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        budget = float(request.form['budget'])
        popularity = float(request.form['popularity'])
        runtime = float(request.form['runtime'])
        release_year = int(request.form['release_year'])
        genre = request.form['genre']

        # Format input
        input_df = preprocess_input(budget, popularity, runtime, release_year, genre)

        # Predict rating
        prediction = model.predict(input_df)[0]
        return render_template('index.html', prediction=f"🎬 Predicted Rating: {round(prediction, 2)}")

    except Exception as e:
        return render_template('index.html', prediction=f"❌ Error: {str(e)}")

# 🔴 ADD THIS PART BELOW!
if __name__ == '__main__':
    print("✅ Flask app is starting...")
    app.run(debug=True)



