# SMS Spam Checker 📱

My first basic ML project. Type in an SMS and it tells you if it looks like spam.

> Practice only. I trained it on made-up data, so don't rely on it for real messages.

## Stack
Python, uv, pandas, scikit-learn, joblib, FastAPI, Uvicorn, Jinja2, htmx 2.0.10

## Run it
From the `ml` folder (needs `train.csv` and `test.csv`):

```bash
uv sync
uv run python phase6.py
uv run uvicorn api_build.main:app --reload
```

Open http://127.0.0.1:8000/

## How it works

**Training:** clean → split → train → `spam_model.joblib`

**App:** browser (htmx) → FastAPI → model → result on the page

| File | What it does |
|---|---|
| `phase6.py` | Trains, tests and saves the model |
| `api_build/main.py` | Loads the model and handles requests |
| `api_build/templates/index.html` | The page and htmx form |
| `api_build/templates/partials/result.html` | The result |

`main.py` gets the model from one folder up using `BASE_DIR.parent`.

## Model
- **Data:** 627 rows, 590 after cleaning (500 ham, 90 spam)
- **Split:** 413 train, 88 validation, 89 test
- **Model:** TF-IDF + balanced logistic regression
- **Test result:** 89/89 correct in the guide run

That perfect score doesn't mean it'll work on real SMS. The data is templated and the test set is small.

## Routes
| Route | What it does |
|---|---|
| `GET /` | Web page |
| `POST /predict` | HTML result for htmx |
| `POST /api/predict` | JSON result |
| `GET /health` | Health check |
| `GET /docs` | API docs |

## Common error
Can't find `phase6.py` or `api_build`? Make sure you're in `ml`, not `api_build`.

## Next up
- [ ] Loading state
- [ ] Better error handling
- [ ] Tests
- [ ] Try real SMS data# intro_to_ml_ai
