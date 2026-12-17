# import necessary libraries
import joblib 
import numpy as np 
from tensorflow.keras.models import load_model
from pydantic import BaseModel
from fastapi import FastAPI,HTTPException
import pandas as pd

# load the model and scaler 
scaler = joblib.load('LSTM_scaler.pkl')
model = load_model('LSTM_model.keras')

# create a FastAPI app
app = FastAPI()

# define the input data model
class Stock(BaseModel):
    prices: list[float]

# define the home route
@app.get("/")
def home():
    return {"message": "Welcome to the Stock Prediction API"}

# defining the prediction endpoint
@app.post("/predict")
def predict(userdata: Stock):
    # convert the input data to a numpy array
    input_data = np.array(userdata.prices).reshape(-1, 1)
    
    # scale the input data
    scaled_data = scaler.transform(input_data)
    
    # reshape the data for LSTM model
    reshaped_data = scaled_data.reshape(1,60,1)
    
    # make the prediction
    prediction = model.predict(reshaped_data)
    
    # inverse transform the prediction to get the original scale
    predicted_price = scaler.inverse_transform(prediction)
    
    return {"predicted_price": float(predicted_price[0][0])}