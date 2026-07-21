from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.user import User
from app.schemas.acs_schemas import ACSScoreResponse
from app.services.acs_inference_service import ACSInferenceService

router = APIRouter(
    prefix="/acs",
    tags=["ACS"],
)

@router.post(
    "/{user_id}/score",
    response_model=ACSScoreResponse,
)
def score_user(
    user_id: UUID,
    technical_scope: bool = False,
    db: Session = Depends(get_db),
):
    service = ACSInferenceService(db_session=db)

    try:
        return service.score_user(
            user_id=user_id,
            technical_scope=technical_scope,
        )

    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=str(e),
        )