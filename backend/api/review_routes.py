"""Authenticated expert actions. Business labels have no implicit future interval."""

import logging
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field, model_validator

from shared.storage.database import DatabaseUnavailable, ReviewConflict
from shared.storage.reviews import review_json

logger = logging.getLogger(__name__)


class ExpertDecision(BaseModel):
    model_config = ConfigDict(extra='forbid')
    tpp_id: str = Field(min_length=1, max_length=100)
    boiler_id: str = Field(min_length=1, max_length=100)
    equipment_id: int | None = Field(default=None, gt=0)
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
        if self.problem_type == 'equipment_fault' and self.equipment_id is None:
            raise ValueError('Для проблемы оборудования выберите оборудование')
        self.comment = self.comment.strip()
        return self


def review_router(store, fleet, authentication, *, select_scope=None):
    if select_scope is None:
        def select_scope(tpp_id, boiler_id):
            return fleet.select(tpp_id, boiler_id).key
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
            scope = select_scope(body.tpp_id, body.boiler_id)
        except DatabaseUnavailable as exc:
            raise HTTPException(503, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(404, str(exc)) from exc
        try:
            result = store.review(
                scope,
                body.equipment_id,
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
            scope,
            body.decision,
        )
        return review_json(result)

    return router
