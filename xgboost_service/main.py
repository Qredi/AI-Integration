from fastapi import FastAPI
from app.api.acs_router import router as acs_router

app = FastAPI(
    title="Qredi ACS Scoring",
    version="0.1.0",
)

app.include_router(acs_router)

@app.get("/health")
def health():
    return {"status": "ACS is running properly"}