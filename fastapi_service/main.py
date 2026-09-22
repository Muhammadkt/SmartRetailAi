from fastapi import FastAPI

from fastapi_service.schemas import DemandRequest
from fastapi_service.predict import predict_sales

app = FastAPI(
    title="Smart Retail AI"
)

@app.get("/")
def home():

    return {
        "message": "Smart Retail AI Running"
    }

@app.post("/predict")

def predict(request: DemandRequest):

    return predict_sales(request)