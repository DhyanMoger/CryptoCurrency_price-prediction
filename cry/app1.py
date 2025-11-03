from flask import Flask, render_template, request, redirect, url_for, session, jsonify
from pydantic import BaseModel, Field, field_validator, ConfigDict
from datetime import datetime
import joblib
import numpy as np

app = Flask(__name__)
app.secret_key = 'your_secret_key'  # Required for session

# Load the trained model
model = joblib.load("random_forest_model.pkl")

# Dummy credentials
VALID_USERNAME = 'admin'
VALID_PASSWORD = 'admin123'

class PredictionInput(BaseModel):
    model_config = ConfigDict(strict=True)
    
    Open: float = Field(gt=0, description="Opening price must be greater than 0")
    High: float = Field(gt=0, description="High price must be greater than 0")
    Low: float = Field(gt=0, description="Low price must be greater than 0")
    Volume: float = Field(gt=0, description="Volume must be greater than 0")
    Market_Cap: float = Field(gt=0, description="Market Cap must be greater than 0")
    Year: int = Field(ge=2000, le=2100, description="Year must be between 2000 and 2100")
    Month: int = Field(ge=1, le=12, description="Month must be between 1 and 12")
    Day: int = Field(ge=1, le=31, description="Day must be between 1 and 31")
    Price_Range: float = Field(default=0)  # Hidden field
    Volatility: float = Field(default=0)   # Hidden field

    def __init__(self, **data):
        super().__init__(**data)
        # Auto-calculate Price_Range and Volatility
        self.Price_Range = self.High - self.Low
        self.Volatility = ((self.High - self.Low) / self.Open) * 100 if self.Open > 0 else 0

    @field_validator('Low')
    @classmethod
    def low_must_be_less_than_high(cls, v, info):
        if 'High' in info.data and v >= info.data['High']:
            raise ValueError('Low price must be less than High price')
        return v

    @field_validator('High')
    @classmethod
    def high_must_be_greater_than_open(cls, v, info):
        if 'Open' in info.data and v < info.data['Open']:
            raise ValueError('High price must be greater than or equal to Open price')
        return v

    @field_validator('Day')
    @classmethod
    def validate_date(cls, v, info):
        if 'Year' in info.data and 'Month' in info.data:
            try:
                datetime(year=info.data['Year'], month=info.data['Month'], day=v)
            except ValueError:
                raise ValueError('Invalid date')
        return v

@app.route('/')
def login():
    error = request.args.get('error')
    return render_template('login.html', error=error)

@app.route('/login', methods=['POST'])
def do_login():
    username = request.form['username']
    password = request.form['password']
    if username == VALID_USERNAME and password == VALID_PASSWORD:
        session['user'] = username
        return redirect(url_for('home'))
    else:
        return redirect(url_for('login', error='Invalid username or password'))

@app.route('/logout')
def logout():
    session.pop('user', None)
    return redirect(url_for('login'))

@app.route('/home')
def home():
    if 'user' not in session:
        return redirect(url_for('login'))
    return render_template('home.html')

@app.route('/validate-input', methods=['POST'])
def validate_input():
    if 'user' not in session:
        return jsonify({'error': 'Unauthorized'}), 401
    
    try:
        data = request.get_json()
        PredictionInput(**data)
        return jsonify({'valid': True})
    except ValueError as e:
        return jsonify({'valid': False, 'error': str(e)})

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if 'user' not in session:
        return redirect(url_for('login'))

    if request.method == 'POST':
        try:
            # Get only the visible input fields
            input_data = {
                "Open": float(request.form['Open']),
                "High": float(request.form['High']),
                "Low": float(request.form['Low']),
                "Volume": float(request.form['Volume']),
                "Market_Cap": float(request.form['Market_Cap']),
                "Year": int(request.form['Year']),
                "Month": int(request.form['Month']),
                "Day": int(request.form['Day'])
            }

            # Create PredictionInput instance which will auto-calculate hidden fields
            validated_data = PredictionInput(**input_data)
            
            # Get all values including auto-calculated ones for prediction
            features = list(validated_data.model_dump().values())
            prediction = model.predict([features])[0]
            
            return render_template("predict.html", 
                                 prediction=f"₹{prediction:.2f}",
                                 input_data=input_data)
            
        except ValueError as e:
            return render_template("predict.html", 
                                 error=str(e),
                                 input_data=request.form)
        except Exception as e:
            return render_template("predict.html", 
                                 error=f"An unexpected error occurred: {str(e)}",
                                 input_data=request.form)
    
    return render_template("predict.html")

@app.route('/about')
def about():
    if 'user' not in session:
        return redirect(url_for('login'))
    return render_template('about.html')

@app.route('/visualization')
def visualization():
    if 'user' not in session:
        return redirect(url_for('login'))
    return render_template("visualization.html")

if __name__ == '__main__':
    app.run(debug=True)
