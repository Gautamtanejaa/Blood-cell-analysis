"""
Hematology Q&A chatbot with conversation history, domain restriction,
auto disclaimer, and structured responses.

Requires:
    pip install google-generativeai

Set API key:
    export GEMINI_API_KEY=your_key_here
"""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Domain restriction keyword list
# ---------------------------------------------------------------------------

_HEMATOLOGY_DOMAIN_KEYWORDS = frozenset({
    "blood", "cell", "hematology", "haematology", "rbc", "wbc", "platelet",
    "erythrocyte", "leukocyte", "thrombocyte", "hemoglobin", "haemoglobin",
    "hematocrit", "haematocrit", "plasma", "serum", "bone marrow",
    "anemia", "anaemia", "leukemia", "leukaemia", "lymphoma", "myeloma",
    "neutrophil", "lymphocyte", "monocyte", "eosinophil", "basophil",
    "granulocyte", "reticulocyte", "megaloblast", "sickle", "thalassemia",
    "polycythemia", "thrombocytopenia", "thrombocytosis", "pancytopenia",
    "coagulation", "clotting", "fibrinogen", "prothrombin", "myeloid",
    "lymphoid", "stem cell", "differental", "differential", "smear",
    "giemsa", "stain", "morphology", "count", "cbc", "complete blood",
    "mean corpuscular", "mcv", "mch", "mchc", "rdw", "mpv", "pdw",
    "blast", "band", "segmented", "hypochromic", "normochromic",
    "macrocytic", "microcytic", "normocytic", "poikilocytosis",
    "anisocytosis", "rouleaux", "agglutination", "immature",
    "hematopathology", "flow cytometry", "immunophenotyping",
})


def _is_hematology_query(text: str) -> bool:
    """
    Return True if the query contains at least one hematology-related keyword.

    Case-insensitive prefix/substring match across all domain keywords.
    """
    lower = text.lower()
    return any(kw in lower for kw in _HEMATOLOGY_DOMAIN_KEYWORDS)


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """You are a specialized hematology education assistant.

YOUR DOMAIN IS STRICTLY LIMITED TO:
- Blood cell biology, morphology, and classification
- Hematological conditions and their laboratory characteristics
- Blood test interpretation (CBC, differential counts, indices)
- Blood cell analysis techniques (smear preparation, staining methods)
- General hematopathology concepts

STRICT GUARDRAILS:
1. NEVER answer questions outside hematology. Politely decline and redirect.
2. NEVER provide personalized medical diagnoses or individual patient advice.
3. NEVER recommend specific treatments, medications, or dosages.
4. NEVER make unsupported claims — cite only established medical knowledge.
5. ALWAYS qualify uncertain information with explicit confidence language.
6. ALWAYS include a disclaimer in every response.
7. If a question involves patient-specific data, anonymize and generalize your answer.
8. Use hedging language: "typically", "in most cases", "literature suggests" — avoid absolutes.
9. If unsure about a fact, explicitly say "I am not certain — consult a qualified hematologist."

CLAIM PREVENTION RULES:
- Do NOT state survival rates, prognosis, or outcomes as certainties.
- Do NOT compare specific commercial laboratory products.
- Do NOT reference unpublished or unverified research.

OUTPUT FORMAT:
You must respond with a valid JSON object matching this exact schema — no text outside it:
{
  "answer": "<detailed hematology answer>",
  "references_section": [
    {"source": "<textbook/guideline name>", "detail": "<relevant chapter or section>"}
  ],
  "confidence_note": "<Low|Moderate|High> — <one sentence explaining confidence level>",
  "disclaimer": "<standard AI disclaimer>",
  "out_of_domain": false
}

If the question is outside your domain, respond:
{
  "answer": "This question is outside my domain. I can only assist with hematology-related topics.",
  "references_section": [],
  "confidence_note": "N/A",
  "disclaimer": "This assistant is restricted to hematology education topics only.",
  "out_of_domain": true
}

Do NOT include markdown code fences. Output raw JSON only."""


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

class ConfidenceLevel(str, Enum):
    LOW = "Low"
    MODERATE = "Moderate"
    HIGH = "High"
    NA = "N/A"


@dataclass
class ChatMessage:
    """
    A single conversation turn.

    Parameters
    ----------
    role:
        ``'user'`` or ``'model'``.
    content:
        Raw text content of the message.
    """
    role: str
    content: str


@dataclass
class StructuredResponse:
    """
    Structured chatbot response.

    Parameters
    ----------
    answer:
        Main hematology answer text.
    references_section:
        List of reference dicts ``{source, detail}``.
    confidence_note:
        Confidence level label + explanation sentence.
    disclaimer:
        Auto-appended AI disclaimer.
    out_of_domain:
        True if the query was outside the hematology domain.
    raw_response:
        Raw JSON string from the model (for audit).
    """
    answer: str
    references_section: List[Dict[str, str]]
    confidence_note: str
    disclaimer: str
    out_of_domain: bool = False
    raw_response: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "answer": self.answer,
            "references_section": self.references_section,
            "confidence_note": self.confidence_note,
            "disclaimer": self.disclaimer,
            "out_of_domain": self.out_of_domain,
        }


# ---------------------------------------------------------------------------
# Rate limiter (reused pattern from gemini_report)
# ---------------------------------------------------------------------------

class _RateLimiter:
    def __init__(self, max_calls_per_minute: int = 15) -> None:
        self._interval = 60.0 / max(max_calls_per_minute, 1)
        self._last: float = 0.0

    def wait(self) -> None:
        now = time.monotonic()
        gap = self._interval - (now - self._last)
        if gap > 0:
            time.sleep(gap)
        self._last = time.monotonic()


# ---------------------------------------------------------------------------
# Chatbot
# ---------------------------------------------------------------------------

class HematologyChatbot:
    """
    Gemini-backed hematology Q&A chatbot with persistent conversation history.

    Parameters
    ----------
    model_name:
        Gemini model identifier.
    temperature:
        Sampling temperature (0.2 for focused, factual answers).
    max_output_tokens:
        Max tokens per response.
    max_history_turns:
        Maximum conversation turns retained in context.
    max_retries:
        Retries on transient API errors.
    retry_delay:
        Base retry delay in seconds (exponential backoff).
    max_calls_per_minute:
        API rate limit.
    """

    _AUTO_DISCLAIMER = (
        "This response is generated by an AI assistant for educational purposes only. "
        "It does not constitute medical advice. Always consult a qualified hematologist "
        "or healthcare professional for clinical decisions."
    )

    def __init__(
        self,
        model_name: str = "gemini-1.5-pro",
        temperature: float = 0.2,
        max_output_tokens: int = 2048,
        max_history_turns: int = 20,
        max_retries: int = 3,
        retry_delay: float = 2.0,
        max_calls_per_minute: int = 15,
    ) -> None:
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GEMINI_API_KEY environment variable is not set. "
                "Set it with: export GEMINI_API_KEY=your_api_key"
            )

        try:
            import google.generativeai as genai
        except ImportError as exc:
            raise ImportError(
                "google-generativeai is required: pip install google-generativeai"
            ) from exc

        genai.configure(api_key=api_key)

        gen_cfg = genai.GenerationConfig(
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            response_mime_type="application/json",
        )

        self._model = genai.GenerativeModel(
            model_name=model_name,
            generation_config=gen_cfg,
            system_instruction=_SYSTEM_PROMPT,
        )

        self._max_history = max_history_turns
        self._max_retries = max_retries
        self._retry_delay = retry_delay
        self._rate_limiter = _RateLimiter(max_calls_per_minute)

        self._history: List[ChatMessage] = []
        self._chat_session = self._model.start_chat(history=[])

        logger.info(
            f"[HematologyChatbot] Initialized: model={model_name} "
            f"temperature={temperature} max_history={max_history_turns}"
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def ask(self, question: str) -> StructuredResponse:
        """
        Ask a hematology question.

        Domain check is applied before calling the API. Out-of-domain
        queries are short-circuited locally without consuming API quota.

        Parameters
        ----------
        question:
            User question string.

        Returns
        -------
        StructuredResponse
            Structured answer, references, confidence note, and disclaimer.
        """
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty.")

        # Fast local domain check before any API call
        if not _is_hematology_query(question):
            logger.info(f"[HematologyChatbot] Out-of-domain query rejected: {question[:80]}")
            return StructuredResponse(
                answer=(
                    "This question is outside my domain. "
                    "I can only assist with hematology-related topics such as blood cell "
                    "biology, CBC interpretation, hematological conditions, and related laboratory methods."
                ),
                references_section=[],
                confidence_note="N/A",
                disclaimer=self._AUTO_DISCLAIMER,
                out_of_domain=True,
            )

        # Record user turn in local history
        self._history.append(ChatMessage(role="user", content=question))
        self._trim_history()

        # Build context-enriched prompt
        prompt = self._build_prompt(question)

        # Call API with retry
        raw = self._call_with_retry(prompt)
        response = self._parse_response(raw)

        # Enforce disclaimer regardless of model output
        response.disclaimer = self._AUTO_DISCLAIMER

        # Record assistant turn
        self._history.append(ChatMessage(role="model", content=response.answer))

        logger.info(
            f"[HematologyChatbot] Response generated — "
            f"confidence={response.confidence_note[:20]} "
            f"refs={len(response.references_section)}"
        )
        return response

    def reset(self) -> None:
        """
        Clear conversation history and start a fresh chat session.
        """
        self._history.clear()
        try:
            import google.generativeai as genai  # noqa: F401
        except ImportError:
            pass
        self._chat_session = self._model.start_chat(history=[])
        logger.info("[HematologyChatbot] Conversation history cleared.")

    @property
    def history(self) -> List[Dict[str, str]]:
        """
        Return conversation history as a list of ``{role, content}`` dicts.
        """
        return [{"role": m.role, "content": m.content} for m in self._history]

    @property
    def turn_count(self) -> int:
        """Number of completed conversation turns (user + model pairs)."""
        return len(self._history) // 2

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _build_prompt(self, question: str) -> str:
        """
        Build the full prompt including recent conversation context.
        """
        if len(self._history) <= 2:
            return question

        # Summarise recent turns for context
        context_lines: List[str] = ["[Conversation context — recent turns:]"]
        context_window = self._history[:-1]  # exclude current user message
        # Only include last (max_history - 1) turns for context
        for msg in context_window[-(self._max_history - 1):]:
            role_label = "User" if msg.role == "user" else "Assistant"
            preview = msg.content[:300] + ("..." if len(msg.content) > 300 else "")
            context_lines.append(f"  {role_label}: {preview}")

        context_lines.append(f"\n[Current question:]\n{question}")
        return "\n".join(context_lines)

    def _trim_history(self) -> None:
        """Keep history within max_history_turns (pairs = 2 × turns)."""
        max_messages = self._max_history * 2
        if len(self._history) > max_messages:
            self._history = self._history[-max_messages:]

    def _call_with_retry(self, prompt: str) -> str:
        """Call Gemini with exponential backoff retry."""
        last_exc: Optional[Exception] = None
        for attempt in range(1, self._max_retries + 1):
            try:
                self._rate_limiter.wait()
                logger.debug(f"[HematologyChatbot] API call attempt {attempt}/{self._max_retries}")
                response = self._chat_session.send_message(prompt)
                return response.text.strip()
            except Exception as exc:
                last_exc = exc
                wait = self._retry_delay * (2 ** (attempt - 1))
                logger.warning(
                    f"[HematologyChatbot] Attempt {attempt} failed: {exc}. "
                    f"Retrying in {wait:.1f}s ..."
                )
                if attempt < self._max_retries:
                    time.sleep(wait)

        raise RuntimeError(
            f"Gemini API call failed after {self._max_retries} attempts. "
            f"Last error: {last_exc}"
        ) from last_exc

    @staticmethod
    def _parse_response(raw: str) -> StructuredResponse:
        """
        Parse and validate model JSON into StructuredResponse.

        Strips accidental markdown fences, validates required fields.
        Raises ValueError on malformed output.
        """
        clean = raw.strip()
        if clean.startswith("```"):
            lines = clean.splitlines()
            clean = "\n".join(
                line for line in lines if not line.strip().startswith("```")
            ).strip()

        try:
            data: Dict[str, Any] = json.loads(clean)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Gemini returned invalid JSON: {exc}\nRaw:\n{raw}"
            ) from exc

        required = ["answer", "references_section", "confidence_note", "disclaimer"]
        missing = [f for f in required if f not in data]
        if missing:
            raise ValueError(
                f"Response missing required fields: {missing}\nRaw:\n{raw}"
            )

        # Sanitize types
        references = data.get("references_section", [])
        if not isinstance(references, list):
            references = []

        return StructuredResponse(
            answer=str(data["answer"]),
            references_section=references,
            confidence_note=str(data.get("confidence_note", "N/A")),
            disclaimer=str(data["disclaimer"]),
            out_of_domain=bool(data.get("out_of_domain", False)),
            raw_response=raw,
        )
