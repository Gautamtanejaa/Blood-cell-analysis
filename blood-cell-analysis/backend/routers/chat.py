"""
Chat endpoints for hematology Q&A.
"""
from __future__ import annotations

import asyncio
import threading

from fastapi import APIRouter, HTTPException, status

from backend.core.logging import get_logger
from backend.models.schemas import ChatAskRequest, ChatAskResponse, ErrorResponse
from reporting.hematology_chatbot import HematologyChatbot


router = APIRouter(prefix="/chat", tags=["Chat"])
logger = get_logger(__name__)

_chatbot: HematologyChatbot | None = None
_chatbot_lock = threading.Lock()


def _get_chatbot() -> HematologyChatbot:
    """Lazy initialize a singleton chatbot instance."""
    global _chatbot
    if _chatbot is None:
        with _chatbot_lock:
            if _chatbot is None:
                _chatbot = HematologyChatbot(temperature=0.2)
    return _chatbot


@router.post(
    "/ask",
    response_model=ChatAskResponse,
    responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
)
async def ask_question(payload: ChatAskRequest) -> ChatAskResponse:
    """
    Ask a hematology question and return a structured response.

    Notes
    -----
    - `history` is accepted for client compatibility, while conversation
      continuity is currently maintained by the server-side chatbot instance.
    """
    try:
        chatbot = _get_chatbot()
        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(None, chatbot.ask, payload.question)

        return ChatAskResponse(
            answer=result.answer,
            references_section=result.references_section,
            confidence_note=result.confidence_note,
            disclaimer=result.disclaimer,
            out_of_domain=result.out_of_domain,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.error(f"Chat request failed: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Chat service unavailable. Verify GEMINI_API_KEY and try again.",
        ) from exc
