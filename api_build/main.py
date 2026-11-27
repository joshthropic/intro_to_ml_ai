from pathlib import Path

import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator
from fastapi import Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates

BASE_DIR = Path(__file__).parent
model = joblib.load(BASE_DIR.parent / "spam_model.joblib")
spam_index = list(model.classes_).index("spam")

app = FastAPI(title="SMS Spam Classifier")


class Message(BaseModel):
    text: str = Field(max_length=1000)

    @field_validator("text")
    @classmethod
    def not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Message cannot be blank")
        return value


def classify(text: str) -> dict:
    probability = float(model.predict_proba([text])[0][spam_index])
    label = str(model.predict([text])[0])
    return {"label": label,
            "spam_probability": round(probability, 3)}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/predict")
def predict(message: Message):
    return classify(message.text)

templates = Jinja2Templates(directory=BASE_DIR / "templates")

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        request=request, name="index.html")


@app.post("/predict", response_class=HTMLResponse)
def predict_html(request: Request, text: str = Form("")):
    text = text.strip()
    context = {}

    if not text:
        context["error"] = "Please enter a message."
    elif len(text) > 1000:
        context["error"] = "Use 1,000 characters or fewer."
    else:
        context.update(classify(text))

    return templates.TemplateResponse(
        request=request,
        name="partials/result.html",
        context=context)