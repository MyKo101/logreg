from fastapi import FastAPI
from logreg.regressor import LogisticModel

app = FastAPI()

model = LogisticModel.load("raisin_model.json")

@app.get("/predict")
def predict(request:dict[str,float]):
    probability = model.predict(**request)
    return {"probability": probability}


