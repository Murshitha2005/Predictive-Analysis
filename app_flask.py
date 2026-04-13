from flask import Flask, render_template, request
import pandas as pd
import joblib
import io
import base64

# Ensure Matplotlib works in a web environment
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt

app = Flask(__name__)

# Load Model and Features
try:
    payload = joblib.load('best_student_model.pkl')
    model = payload['model']
    features = payload['features']
except Exception as e:
    print(f"Error loading model: {e}")
    model, features = None, []

@app.route('/')
def home():
    return render_template('index.html', prediction_text=None, graph_url=None, status=None)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # 1. Capture and Process Input
        data = request.form.to_dict()
        df_input = pd.DataFrame([data])
        
        # Convert numeric inputs
        m_score = pd.to_numeric(data.get('math score', 0), errors='coerce')
        r_score = pd.to_numeric(data.get('reading score', 0), errors='coerce')

        # 2. AI Prediction
        df_encoded = pd.get_dummies(df_input)
        final_input = df_encoded.reindex(columns=features, fill_value=0)
        raw_prediction = model.predict(final_input)[0]
        
        # 3. Format result as percentage
        # (Assuming model returns 0-100 or 0-1)
        if 0 <= raw_prediction <= 1.0:
            result = round(raw_prediction * 100, 2)
        else:
            result = round(raw_prediction, 2)

        # 4. CUSTOM LOGIC: Outstanding, Pass, Fail
        if m_score > 95 and r_score > 95:
            status = "Outstanding 🌟"
            category = "success" # For CSS styling in HTML
        elif m_score > 35 and r_score > 35:
            status = "Pass ✅"
            category = "info"
        else:
            status = "Fail ⚠️"
            category = "danger"

        # 5. Create Visual Graph
        plt.figure(figsize=(6, 4))
        categories = ['Math', 'Reading', 'AI Prediction']
        values = [float(m_score), float(r_score), result]
        
        bars = plt.bar(categories, values, color=['#3498db', '#5dade2', '#2c3e50'])
        
        for bar in bars:
            yval = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2, yval + 1, f'{yval}%', ha='center', va='bottom')

        plt.ylabel('Score (%)')
        plt.title('Student Performance Numerical Analysis')
        plt.ylim(0, 115)
        
        # Save Plot to Base64
        img = io.BytesIO()
        plt.savefig(img, format='png', bbox_inches='tight')
        img.seek(0)
        graph_url = base64.b64encode(img.getvalue()).decode()
        plt.close()

        return render_template('index.html', 
                               prediction_text=f'Predicted Final Score: {result}%',
                               status=f'Status: {status}',
                               category=category,
                               graph_url=graph_url)
                               
    except Exception as e:
        return render_template('index.html', prediction_text=f"Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)