# Qredi AI Integration

The machine learning side of **Qredi**, an alternative credit scoring platform for Indonesian small businesses (UMKM) that lack formal credit history.

| Service | What it does |
|---|---|
| [`xgboost_service`](./xgboost_service) | Turns QRIS transactions and loan history into a credit score, with the reasons behind it |
| [`agent_service`](./agent_service) | A chat assistant that answers business owners' questions about their own sales and score |

Both work with the database owned by [Qredi_Backend](https://github.com/Qredi/Qredi_Backend).

**Stack:** Python, FastAPI, XGBoost, SHAP, scikit-learn, Optuna, MLflow, pandas, PostgreSQL, Docker

## Scoring service

```mermaid
flowchart LR
    A[QRIS transactions<br/>+ loan history] --> B[Feature engineering]
    B --> C[XGBoost]
    C --> D[Calibration]
    D --> E[Score 0-100<br/>+ risk level]
    C --> F[SHAP explanation]
```

### The model

- **Training data:** Kaggle's [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) dataset. Real QRIS data with repayment outcomes wasn't available, so this stands in for it.
- **Features:** 13 engineered features that can be calculated from both Home Credit and QRIS data.
- **Calibration:** a sigmoid (Platt) step corrects the raw model output, which overestimates default risk.
- **Tracking:** experiments were logged in MLflow. The live service only loads the exported model files, so it never depends on MLflow.

| Feature group | Features |
|---|---|
| Revenue | Total income, average monthly income, average ticket size |
| Cash flow | Income volatility, balance volatility |
| Credit usage | Average and maximum utilization |
| Repayment | Late payment rate, worst days past due, receivable trend |
| Activity | Active months ratio, months since last activity, tenure |

Five more QRIS-only features, such as repeat customers and refund rate, are already calculated but don't affect the score yet. Home Credit has no equivalent, so the model needs retraining on real QRIS data to use them.

### Reading a score

The score runs from 0 to 100, and higher means safer. It ranks a business against a reference group, so **it is not a probability of repayment**.

| Score | Risk level |
|---|---|
| 70 and above | Low |
| 40 to 69.9 | Medium |
| Below 40 | High |

Each response includes a plain-language explanation. Adding `technical_scope=true` also returns the default probability and the top five SHAP drivers. Businesses with no loan history are marked `is_cold_start`, because their score rests on less evidence.

### Run it

Set up the [backend](https://github.com/Qredi/Qredi_Backend) first, since it creates the database tables. You also need [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Qredi/AI-Integration.git
cd AI-Integration/xgboost_service
uv sync
```

Create a `.env` file using the same values as the backend:

```env
DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:5432/qredi
INTERNAL_SERVICE_TOKEN=<same token as the backend>
```

Start it and request a score:

```bash
uv run uvicorn main:app --port 8002

curl -X POST "http://localhost:8002/acs/<user_id>/score?technical_scope=true" \
  -H "Authorization: Bearer <INTERNAL_SERVICE_TOKEN>"
```

Each request also saves the result to the `scores` table.

## Assistant service

Led by a Qredi teammate. It answers business owners' questions about their own transactions and score, using read-only database access and safety rules enforced in code. See [`AGENTS.md`](./agent_service/AGENTS.md) for its design and setup.

## Limitations

- The model hasn't been validated on real QRIS data or real UMKM repayments.
- The reference group comes from synthetic demo data, and its default probabilities sit very close together. Small changes in the model's output can move the score a lot.
- This is a hackathon prototype and shouldn't be used for real lending decisions.

## Next steps

1. Retrain and recalibrate on real QRIS and repayment data, including the five QRIS-only features.
2. Compare the new model with the current one on the same businesses before switching.

## Credits

Built by the Qredi team for the 2026 Bank Indonesia x OJK hackathon, where it placed in the Top 40 of the student category. Dymasius Rendragraha built the scoring model and `xgboost_service`. A teammate led the assistant in `agent_service`, and Dymasius connected it to the credit scores and helped test it.
