"""
Gemini-based clinical report generator for blood cell analysis.

Requires:
    pip install google-generativeai

Set the API key as an environment variable:
    export GEMINI_API_KEY=your_key_here
"""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Guardrail system prompt
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """You are a clinical pathology assistant specialized in blood cell analysis.
Your role is strictly limited to generating structured medical reports based on provided blood cell image analysis results.

STRICT GUARDRAILS:
1. You MUST only analyze and report on the structured data provided to you.
2. You MUST NOT provide diagnoses, prescriptions, or treatment recommendations.
3. You MUST NOT speculate beyond the data provided.
4. You MUST always include a disclaimer that the report is AI-generated and requires expert pathologist review.
5. You MUST NOT generate any content unrelated to blood cell analysis.
6. You MUST NOT identify or reference any personal patient information beyond the provided record ID.
7. If data is ambiguous or incomplete, explicitly state the limitation — do not invent values.
8. All confidence levels must be described as: Low (<0.5), Moderate (0.5–0.75), or High (>0.75).

OUTPUT FORMAT:
You must respond with a valid JSON object matching this exact schema:
{
  "report_id": "<string>",
  "summary": "<1–2 sentence overview>",
  "cell_composition": [
    {"cell_type": "<name>", "count": <int>, "percentage": <float>, "confidence": <float>}
  ],
  "findings": ["<finding_1>", "<finding_2>"],
  "anomalies": [
    {"type": "<anomaly_type>", "severity": "mild|moderate|severe", "description": "<string>"}
  ],
  "quality_notes": "<string describing image or data quality issues, or 'None'>",
  "recommendations": ["<recommendation_1>"],
  "disclaimer": "<string>",
  "report_generated_at": "<ISO-8601 UTC timestamp>"
}

Do NOT include any text outside the JSON object. Do NOT include markdown code fences."""


# ---------------------------------------------------------------------------
# Input / Output dataclasses
# ---------------------------------------------------------------------------

@dataclass
class AnalysisInput:
    """
    Structured input for the clinical report generator.

    Parameters
    ----------
    record_id:
        Anonymized patient or sample record identifier.
    image_id:
        Identifier of the analyzed image.
    classification_results:
        List of dicts: ``[{class_name, count, confidence}, ...]``.
    detection_results:
        List of dicts: ``[{bbox, class_name, confidence}, ...]``.
    image_metadata:
        Optional image metadata: ``{width, height, stain_type, magnification}``.
    additional_notes:
        Any additional context provided by the operator.
    """
    record_id: str
    image_id: str
    classification_results: List[Dict[str, Any]] = field(default_factory=list)
    detection_results: List[Dict[str, Any]] = field(default_factory=list)
    image_metadata: Optional[Dict[str, Any]] = None
    additional_notes: Optional[str] = None

    def to_prompt_json(self) -> str:
        """Serialize to a compact JSON string for the model prompt."""
        payload = {
            "record_id": self.record_id,
            "image_id": self.image_id,
            "classification_results": self.classification_results,
            "detection_results": self.detection_results,
            "image_metadata": self.image_metadata or {},
            "additional_notes": self.additional_notes or "",
        }
        return json.dumps(payload, indent=2)


@dataclass
class ClinicalReport:
    """
    Structured clinical report returned by the generator.

    Parameters
    ----------
    report_id:
        Unique report identifier.
    summary:
        High-level summary of findings.
    cell_composition:
        List of cell type counts and percentages.
    findings:
        Textual findings derived from the analysis.
    anomalies:
        Detected anomalies with severity and description.
    quality_notes:
        Notes on image or data quality.
    recommendations:
        Non-diagnostic recommendations (e.g., re-scan, expert review).
    disclaimer:
        AI-generated report disclaimer.
    report_generated_at:
        ISO-8601 UTC timestamp.
    raw_response:
        Raw JSON string returned by Gemini (for audit/logging).
    """
    report_id: str
    summary: str
    cell_composition: List[Dict[str, Any]]
    findings: List[str]
    anomalies: List[Dict[str, Any]]
    quality_notes: str
    recommendations: List[str]
    disclaimer: str
    report_generated_at: str
    raw_response: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "report_id": self.report_id,
            "summary": self.summary,
            "cell_composition": self.cell_composition,
            "findings": self.findings,
            "anomalies": self.anomalies,
            "quality_notes": self.quality_notes,
            "recommendations": self.recommendations,
            "disclaimer": self.disclaimer,
            "report_generated_at": self.report_generated_at,
        }


# ---------------------------------------------------------------------------
# Rate limiter
# ---------------------------------------------------------------------------

class _TokenBucketRateLimiter:
    """
    Simple token-bucket rate limiter.

    Enforces a maximum number of calls per second by sleeping when the
    minimum inter-call interval has not elapsed.
    """

    def __init__(self, max_calls_per_minute: int = 10) -> None:
        self._min_interval = 60.0 / max(max_calls_per_minute, 1)
        self._last_call: float = 0.0

    def wait(self) -> None:
        """Block until the next call is allowed."""
        now = time.monotonic()
        elapsed = now - self._last_call
        wait_time = self._min_interval - elapsed
        if wait_time > 0:
            logger.debug(f"[RateLimit] Waiting {wait_time:.2f}s before next API call")
            time.sleep(wait_time)
        self._last_call = time.monotonic()


# ---------------------------------------------------------------------------
# Gemini report generator
# ---------------------------------------------------------------------------

class GeminiReportGenerator:
    """
    Gemini-based clinical report generator.

    Loads the API key from the ``GEMINI_API_KEY`` environment variable.

    Parameters
    ----------
    model_name:
        Gemini model identifier.
    temperature:
        Sampling temperature (0.2 for deterministic clinical output).
    max_output_tokens:
        Maximum tokens in the generated response.
    max_retries:
        Number of retries on transient API errors.
    retry_delay_seconds:
        Base delay (seconds) between retries (exponential backoff).
    max_calls_per_minute:
        Rate limit: maximum API calls per minute.
    """

    def __init__(
        self,
        model_name: str = "gemini-1.5-pro",
        temperature: float = 0.2,
        max_output_tokens: int = 2048,
        max_retries: int = 3,
        retry_delay_seconds: float = 2.0,
        max_calls_per_minute: int = 10,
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

        self._generation_config = genai.GenerationConfig(
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            response_mime_type="application/json",
        )

        self._model = genai.GenerativeModel(
            model_name=model_name,
            generation_config=self._generation_config,
            system_instruction=_SYSTEM_PROMPT,
        )

        self._max_retries = max_retries
        self._retry_delay = retry_delay_seconds
        self._rate_limiter = _TokenBucketRateLimiter(max_calls_per_minute)

        logger.info(
            f"[GeminiReportGenerator] Initialized: model={model_name} "
            f"temperature={temperature}"
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(self, analysis_input: AnalysisInput) -> ClinicalReport:
        """
        Generate a structured clinical report from analysis results.

        Parameters
        ----------
        analysis_input:
            Structured blood cell analysis results.

        Returns
        -------
        ClinicalReport
            Parsed and validated clinical report.

        Raises
        ------
        ValueError:
            If the model returns malformed or schema-invalid JSON.
        RuntimeError:
            If all retries are exhausted.
        """
        user_message = (
            "Generate a structured clinical blood cell analysis report "
            "for the following analysis data:\n\n"
            + analysis_input.to_prompt_json()
        )

        raw_response = self._call_with_retry(user_message)
        return self._parse_response(raw_response)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _call_with_retry(self, message: str) -> str:
        """
        Call the Gemini API with exponential backoff retry.

        Returns
        -------
        str
            Raw text response from the model.
        """
        last_exc: Optional[Exception] = None

        for attempt in range(1, self._max_retries + 1):
            try:
                self._rate_limiter.wait()
                logger.debug(f"[GeminiReportGenerator] API call attempt {attempt}/{self._max_retries}")
                response = self._model.generate_content(message)
                text = response.text.strip()
                logger.debug(f"[GeminiReportGenerator] Response received ({len(text)} chars)")
                return text
            except Exception as exc:
                last_exc = exc
                wait = self._retry_delay * (2 ** (attempt - 1))
                logger.warning(
                    f"[GeminiReportGenerator] Attempt {attempt} failed: {exc}. "
                    f"Retrying in {wait:.1f}s ..."
                )
                if attempt < self._max_retries:
                    time.sleep(wait)

        raise RuntimeError(
            f"Gemini API call failed after {self._max_retries} attempts. "
            f"Last error: {last_exc}"
        ) from last_exc

    @staticmethod
    def _parse_response(raw: str) -> ClinicalReport:
        """
        Parse and validate the model's JSON response into a ``ClinicalReport``.

        Raises
        ------
        ValueError:
            On JSON parse error or missing required fields.
        """
        # Strip markdown code fences if model included them despite instructions
        clean = raw.strip()
        if clean.startswith("```"):
            lines = clean.splitlines()
            clean = "\n".join(
                line for line in lines
                if not line.strip().startswith("```")
            ).strip()

        try:
            data: Dict[str, Any] = json.loads(clean)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Gemini returned invalid JSON: {exc}\nRaw response:\n{raw}"
            ) from exc

        required_fields = [
            "report_id", "summary", "cell_composition", "findings",
            "anomalies", "quality_notes", "recommendations",
            "disclaimer", "report_generated_at",
        ]
        missing = [f for f in required_fields if f not in data]
        if missing:
            raise ValueError(
                f"Gemini response missing required fields: {missing}\n"
                f"Raw response:\n{raw}"
            )

        return ClinicalReport(
            report_id=str(data["report_id"]),
            summary=str(data["summary"]),
            cell_composition=list(data.get("cell_composition", [])),
            findings=list(data.get("findings", [])),
            anomalies=list(data.get("anomalies", [])),
            quality_notes=str(data.get("quality_notes", "")),
            recommendations=list(data.get("recommendations", [])),
            disclaimer=str(data["disclaimer"]),
            report_generated_at=str(data["report_generated_at"]),
            raw_response=raw,
        )


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------

def generate_clinical_report(
    record_id: str,
    image_id: str,
    classification_results: List[Dict[str, Any]],
    detection_results: List[Dict[str, Any]],
    image_metadata: Optional[Dict[str, Any]] = None,
    additional_notes: Optional[str] = None,
    model_name: str = "gemini-1.5-pro",
    temperature: float = 0.2,
) -> Dict[str, Any]:
    """
    One-shot convenience function to generate a clinical report.

    Parameters
    ----------
    record_id:
        Anonymized sample or patient record ID.
    image_id:
        Identifier of the analyzed image.
    classification_results:
        List of dicts: ``[{class_name, count, confidence}, ...]``.
    detection_results:
        List of dicts: ``[{bbox, class_name, confidence}, ...]``.
    image_metadata:
        Optional image metadata dict.
    additional_notes:
        Optional operator notes.
    model_name:
        Gemini model to use.
    temperature:
        Sampling temperature (default 0.2).

    Returns
    -------
    dict
        JSON-serializable clinical report.
    """
    generator = GeminiReportGenerator(
        model_name=model_name,
        temperature=temperature,
    )
    analysis = AnalysisInput(
        record_id=record_id,
        image_id=image_id,
        classification_results=classification_results,
        detection_results=detection_results,
        image_metadata=image_metadata,
        additional_notes=additional_notes,
    )
    report = generator.generate(analysis)
    return report.to_dict()
