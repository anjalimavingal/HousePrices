from fastapi import FastAPI
import joblib
import numpy as np
import pandas as pd
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

model = joblib.load("model/model.pkl")

# origins = [
#     "http://localhost:4200",
#     "http://127.0.0.1:4200"
# ]

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/predict")
def predict(data: dict):
    features = np.array(list(data.values())).reshape(1, -1)
    columns = pd.read_csv('data/boston.csv').columns.tolist()[:-1]
    df = pd.DataFrame(features, columns=columns)
    df = df.apply(pd.to_numeric)
    prediction = float(model.predict(df)[0])
    return prediction