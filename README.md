# Customer Churn Prediction for Logistics Services (Python • SageMaker-ready • Power BI)

End-to-end churn modeling pipeline with **scikit-learn**, exportable to **SageMaker**, and with
**Power BI**-friendly outputs.

## Quickstart (Local)
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Train
python src/train.py --data data/sample.csv --outdir artifacts/

# Serve locally (for testing inference)
python src/serve.py --model artifacts/model.pkl --port 8000
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"features":[0.4,1,23,5,0]}'
```

## Files
```
logistics-churn-prediction/
├─ src/
│  ├─ train.py
│  └─ serve.py
├─ artifacts/            # trained model artifacts (gitignored)
├─ conf/
│  ├─ config.yaml
│  └─ config.example.yaml
├─ data/
│  └─ sample.csv
├─ requirements.txt
├─ .gitignore
└─ .github/workflows/python-ci.yml
```

## Export for Power BI
- After predictions, a CSV is written to `artifacts/predictions.csv` for easy import.

## Git Commands
```bash
git init
git add .
git commit -m "Initial commit: Logistics Churn Prediction"
git branch -M main
git remote add origin https://github.com/vallurun/logistics-churn-prediction.git
git push -u origin main
```
