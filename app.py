from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib
import pandas as pd

app = FastAPI(title="IRIS Flower Classifier")

model = joblib.load("iris_rf_model.pkl")

class IrisInput(BaseModel):
    sepal_length: float = Field(..., ge=4.0, le=8.0, description="Sepal length in cm")
    sepal_width: float = Field(..., ge=2.0, le=4.5, description="Sepal width in cm")
    petal_length: float = Field(..., ge=1.0, le=7.0, description="Petal length in cm")
    petal_width: float = Field(..., ge=0.1, le=2.5, description="Petal width in cm")

@app.get("/")
def home():
    return {"message": "IRIS Classifier is running. Go to /docs to test."}

@app.post("/predict")
def predict(data: IrisInput):
    features = pd.DataFrame(
        [[data.sepal_length, data.sepal_width, data.petal_length, data.petal_width]],
        columns=["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"],
    )
    prediction = model.predict(features)[0]
    return {"species": prediction}