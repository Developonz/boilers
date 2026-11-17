"""Authenticated expert actions. Business labels have no implicit future interval."""

import logging
from typing import Literal

from database import DatabaseUnavailable, ReviewConflict
from fastapi import APIRouter, Depends, HTTPException, Response
from monitoring import review_json
from pydantic import BaseModel, Field, model_validator

logger = logging.getLogger(__name__)


class ExpertDecision(BaseModel):
    tpp_id: str = Field(min_length=1, max_length=100)
    boiler_id: str = Field(min_length=1, max_length=100)
    f_id: int = Field(gt=0)
    observation_id: int = Field(gt=0)
    decision: Literal["confirmed", "rejected", "withdrawn"]
    problem_type: Literal[
        "sensor_fault", "equipment_fault", "process_anomaly", "false_alarm", "regime_change"
    ]
    comment: str = Field(default="", max_length=4000)
    supersedes_id: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def matching_problem_type(self):
        if self.decision == "withdrawn" and self.supersedes_id is None:
            raise ValueError("Для отмены опровержения укажите предыдущее решение")
        confirming = self.problem_type in ("sensor_fault", "equipment_fault", "process_anomaly")
        if confirming != (self.decision == "confirmed"):
            raise ValueError("Тип проблемы не соответствует подтверждению/опровержению")
        self.comment = self.comment.strip()
        return self


def review_router(store, fleet, authentication):
    router = APIRouter(prefix="/api")

    @router.get("/expert-review-capabilities")
    def capabilities(response: Response, user: dict = Depends(authentication)):
        response.headers["Cache-Control"] = "no-store"
        try:
            store.initialize()
        except DatabaseUnavailable as exc:
            return dict(canReview=False, reason=str(exc))
        return dict(canReview=True, canWithdraw=True, reason=None)

    @router.post("/expert-reviews")
    def save_review(body: ExpertDecision, user: dict = Depends(authentication)):
        try:
            boiler = fleet.select(body.tpp_id, body.boiler_id)
        except RuntimeError as exc:
            raise HTTPException(404, str(exc)) from exc
        try:
            result = store.review(
                boiler.key,
                body.f_id,
                body.observation_id,
                body.decision,
                body.problem_type,
                body.comment,
                body.supersedes_id,
            )
        except ReviewConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except DatabaseUnavailable as exc:
            raise HTTPException(503, str(exc)) from exc
        logger.info(
            "Expert review %s: actor=%s, scope=%s, decision=%s",
            result["id"],
            user["sub"],
            boiler.key,
            body.decision,
        )
        return review_json(result)

    return router
