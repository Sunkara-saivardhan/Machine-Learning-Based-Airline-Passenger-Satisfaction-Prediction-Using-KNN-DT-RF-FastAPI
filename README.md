# Airline Passenger Satisfaction API

Compare three scikit-learn classifiers and serve passenger satisfaction predictions through FastAPI.

## Problem

Predict whether a passenger is satisfied or neutral/dissatisfied using travel information and service ratings.

## Tech stack

Python, scikit-learn, pandas, Joblib, FastAPI, Pydantic, Uvicorn

## Features

Compare K-nearest neighbors, decision tree, and random forest. Submit a structured passenger record to `POST /predict`.

## Approach

The notebook builds preprocessing pipelines for numerical and categorical features. It compares models using accuracy, classification reports, and confusion matrices. The API loads a serialized pipeline to make predictions.

The saved notebook reports **93.27%** held-out accuracy for KNN and **94.68%** for the decision tree. Random forest has **95.99%** mean accuracy across five cross-validation folds. Its held-out evaluation cell calls the decision-tree model, so the notebook does not establish a separate random-forest test accuracy.

## Run locally

Clone the repository and create a virtual environment.

```bash
git clone https://github.com/Sunkara-saivardhan/Machine-Learning-Based-Airline-Passenger-Satisfaction-Prediction-Using-KNN-DT-RF-FastAPI.git
cd Machine-Learning-Based-Airline-Passenger-Satisfaction-Prediction-Using-KNN-DT-RF-FastAPI
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn main:app --reload
```

Start from the repository root with `model.pkl` present. Open `http://127.0.0.1:8000/docs`, then use **POST /predict → Try it out** to see the current schema and submit a synthetic record. The [hosted Swagger page](https://machine-learning-based-airline-passenger.onrender.com/docs) is also available as a deployment link. To retrain, supply the airline satisfaction CSV separately and set its path in a local copy of the notebook.

## Project structure

`airline_satisfaction.ipynb` compares models. `model.pkl` is the inference artifact. `main.py` serves the API. `requirements.txt` lists API dependencies.

## Screenshot

<!-- Add a screenshot in docs/ or assets/ and link it here. -->

_Swagger prediction request and response to be added._
