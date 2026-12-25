import logging
import re
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator

from app.services.qa_service import answer_question

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1",
    tags=["Question Answering"],
)


class QuestionRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="Employee question in English only.",
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("Question cannot be empty or contain only spaces.")

        # Reject Arabic characters in the question.
        if re.search(r"[\u0600-\u06FF]", value):
            raise ValueError("Please submit your question in English only.")

        # Require at least one English alphabetic character.
        if not re.search(r"[A-Za-z]", value):
            raise ValueError("Please enter a valid English question.")

        return value


class SourceReference(BaseModel):
    document_name: str
    page_number: int
    relevance_score: float


class QuestionResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceReference]
    status: Literal["success", "not_found"]


@router.post(
    "/ask",
    response_model=QuestionResponse,
    summary="Ask an HR policy question",
    description=(
    "Submit an English question and receive an "
    "evidence-based English answer with original PDF source references."
   ),
)
async def ask_question(
    request: QuestionRequest,
) -> QuestionResponse:

    try:
        result = await answer_question(
            question=request.question,
        )

        return QuestionResponse(**result)

    except Exception as error:
        logger.exception("Failed to process an HR policy question.")

        raise HTTPException(
            status_code=500,
            detail=("An internal error occurred while " "processing the question."),
        ) from error
