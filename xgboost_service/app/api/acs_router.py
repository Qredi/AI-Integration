from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.user import User
from app.schemas.acs_schemas import ACSScoreResponse
from app.services.acs_scoring_orchestrator import score_and_write
from app.core.security import verify_internal_service_token

router = APIRouter(
    prefix="/acs",
    tags=["ACS"],
)

@router.post(
    "/{user_id}/score",
    response_model=ACSScoreResponse,
    dependencies=[Depends(verify_internal_service_token)],
)
def score_user(
    user_id: UUID,
    technical_scope: bool = False,
    db: Session = Depends(get_db),
):
    try:
        return score_and_write(db, user_id, technical_scope=technical_scope)
    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e),
        )