# Who Owns Who?
A machine learning web app that estimates smartphone addiction from 10 questions about daily phone use. It uses a tuned XGBoost model, chosen after comparing 22 models, with SHAP used to explain what drives its predictions. Built with FastAPI, tested by GitHub Actions and deployed on Render, Demonstrating a complete CI/CD pipeline.

## Run it live
[Who Owns Who?](https://who-owns-who.onrender.com/)
## Run locally
    py -3.13 -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements-dev.txt
    pytest
    uvicorn main:app --reload      # http://127.0.0.1:8000

## Thank You 💖
