import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from fastapi import FastAPI
from pydantic import BaseModel, Field
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

_data = pd.read_csv("./heartattack_data.csv")
_data.columns
raw_data = _data.drop(
    [
        "Patient ID",
        "Physical Activity Days Per Week",
        "Country",
        "Continent",
        "Hemisphere",
    ],
    axis=1,
)

raw_data[["Systolic BP", "Diastolic BP"]] = (
    raw_data["Blood Pressure"]
    .str.split("/", expand=True)
    .apply(pd.to_numeric, errors="coerce")
)
raw_data.loc[raw_data["Sex"] == "Male", "Sex"] = 1
raw_data.loc[raw_data["Sex"] == "Female", "Sex"] = 0
raw_data["Sex"] = raw_data["Sex"].astype(int)
raw_data.loc[raw_data["Diet"] == "Healthy", "Diet"] = 0
raw_data.loc[raw_data["Diet"] == "Average", "Diet"] = 1
raw_data.loc[raw_data["Diet"] == "Unhealthy", "Diet"] = 2
raw_data["Diet"] = raw_data["Diet"].astype(int)
raw_data.drop("Blood Pressure", axis=1, inplace=True)

therads = int(joblib.cpu_count() * 0.75)
x = raw_data.drop("Heart Attack Risk", axis=1)
y = raw_data["Heart Attack Risk"]


# ## Selected Features
#
# - BMI
# - Age
# - Cholesterol
# - Income
# - Systolic BP
# - Diastolic BP
# - Sedentary Hours Per Day
# - Triglycerides
# - Sleep Hours Per Day
# - Heart Rate
# - Exercise Hours Per Week

input = raw_data[
    [
        "BMI",
        "Age",
        "Cholesterol",
        "Income",
        "Systolic BP",
        "Diastolic BP",
        "Sedentary Hours Per Day",
        "Triglycerides",
        "Sleep Hours Per Day",
        "Heart Rate",
        "Exercise Hours Per Week",
    ]
]

scaler = StandardScaler().fit(input.values)
standard_data = scaler.transform(input.values)
xd_train, xd_test, yd_train, yd_test = train_test_split(
    standard_data,
    raw_data["Heart Attack Risk"].values,
    random_state=9,
    test_size=0.25,
    stratify=np.array(raw_data["Heart Attack Risk"]),
)


hgbt_model = HistGradientBoostingClassifier(
    random_state=9, learning_rate=0.005, max_depth=3
)
hgbt_model.fit(xd_train, yd_train)

# server.py
model = hgbt_model
app = FastAPI()


class ModelData(BaseModel):
    bmi: int = Field(..., ge=10, le=60)
    age: int = Field(..., ge=12, le=120)
    cholesterol: int = Field(..., ge=100, le=450)
    income: int = Field(..., ge=20000, le=400000)
    systolic_bp: float = Field(..., ge=80, le=200)
    diastolic_bp: float = Field(..., ge=50, le=150)
    sedentary_hours_per_day: float = Field(..., ge=0, le=18)
    triglycerides: int = Field(..., ge=25, le=800)
    sleep_hours_per_day: float = Field(..., ge=4, le=15)
    heart_rate: int = Field(..., ge=30, le=120)
    exercise_hours_per_week: float = Field(..., ge=0, le=20)


@app.post("/predict")
def predict(userdata: ModelData):
    d = [
        userdata.bmi,
        userdata.age,
        userdata.cholesterol,
        userdata.income,
        userdata.systolic_bp,
        userdata.diastolic_bp,
        userdata.sedentary_hours_per_day,
        userdata.triglycerides,
        userdata.sleep_hours_per_day,
        userdata.heart_rate,
        userdata.exercise_hours_per_week,
    ]

    norm_input = scaler.transform([d])
    norm_input = norm_input.reshape(1, -1)

    
    which = None
    probability = None
    pred_prob = model.predict_proba(norm_input)[0]
    if pred_prob[0] > pred_prob[1]:
        which = False
        probability = round(pred_prob[0] * 100, 2)
    else:
        which = True
        probability = round(pred_prob[1] * 100, 2)

    return {"prediction": which, "probability": probability}


# Mount پوشه static
app.mount("/", StaticFiles(directory="static", html=True), name="static")
