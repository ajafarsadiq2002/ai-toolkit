import base64
import io
import os
import textwrap
from typing import Any, Optional

import fitz
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from huggingface_hub import InferenceClient
from openai import OpenAI
from pydantic import BaseModel, Field

from logger_wrapper import LOGGER

load_dotenv()

AI_PROVIDER = os.getenv("AI_PROVIDER", "openai").strip().lower()
VALID_PROVIDERS = {"openai", "huggingface"}

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
HF_TOKEN = os.getenv("HF_TOKEN")

OPENAI_TEXT_MODEL = os.getenv("OPENAI_TEXT_MODEL", "gpt-4o-mini")
OPENAI_IMAGE_MODEL = os.getenv("OPENAI_IMAGE_MODEL", "dall-e-3")

HF_SUMMARY_MODEL = os.getenv("HF_SUMMARY_MODEL", "Qwen/Qwen2.5-7B-Instruct")
HF_CODE_MODEL = os.getenv("HF_CODE_MODEL", "Qwen/Qwen2.5-Coder-32B-Instruct")
HF_EMAIL_MODEL = os.getenv("HF_EMAIL_MODEL", "Qwen/Qwen2.5-7B-Instruct")
HF_PDF_MODEL = os.getenv("HF_PDF_MODEL", "Qwen/Qwen2.5-7B-Instruct")
HF_IMAGE_MODEL = os.getenv("HF_IMAGE_MODEL", "black-forest-labs/FLUX.1-schnell")

openai_client: Optional[OpenAI] = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None
hf_client: Optional[InferenceClient] = InferenceClient(api_key=HF_TOKEN) if HF_TOKEN else None

app = FastAPI(title="AI Content Toolkit", version="1.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")


class SummarizeRequest(BaseModel):
    text: str = Field(..., description="Text to summarize")


class CodeExplainRequest(BaseModel):
    code: str = Field(..., description="Code snippet to explain")


class EmailRequest(BaseModel):
    bullets: str = Field(..., description="Bullet points for email generation")
    tone: str = Field(..., description="Email tone: formal, casual, or persuasive")


class ImageRequest(BaseModel):
    prompt: str = Field(..., description="Prompt used to generate image")


def _ensure_provider_config() -> None:
    if AI_PROVIDER not in VALID_PROVIDERS:
        raise RuntimeError("AI_PROVIDER must be one of: openai, huggingface")

    if AI_PROVIDER == "openai" and not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is required when AI_PROVIDER=openai")

    if AI_PROVIDER == "huggingface" and not HF_TOKEN:
        raise RuntimeError("HF_TOKEN is required when AI_PROVIDER=huggingface")


@app.on_event("startup")
async def on_startup() -> None:
    _ensure_provider_config()
    LOGGER.info("[App] AI Content Toolkit startup complete. provider=%s", AI_PROVIDER)


@app.get("/")
async def root() -> FileResponse:
    LOGGER.info("[Root] Serving static index page")
    return FileResponse("static/index.html")


def _response_text(response: object) -> str:
    text_value: Optional[str] = getattr(response, "output_text", None)
    if text_value:
        return text_value.strip()

    parts: list[str] = []
    output_items = getattr(response, "output", []) or []
    for item in output_items:
        for content in getattr(item, "content", []) or []:
            if getattr(content, "type", "") == "output_text":
                value = getattr(content, "text", "")
                if value:
                    parts.append(value)
    return "\n".join(parts).strip()


def _hf_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
                continue

            if isinstance(item, dict):
                text_val = item.get("text")
                if text_val:
                    parts.append(str(text_val))
        return "\n".join(parts).strip()

    return str(content).strip() if content is not None else ""


def _generate_text(
    system_prompt: str,
    user_prompt: str,
    max_tokens: int,
    hf_model: str,
) -> str:
    if AI_PROVIDER == "openai":
        if not openai_client:
            raise RuntimeError("OpenAI client is not initialized.")

        response = openai_client.responses.create(
            model=OPENAI_TEXT_MODEL,
            input=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_output_tokens=max_tokens,
        )
        return _response_text(response)

    if not hf_client:
        raise RuntimeError("Hugging Face client is not initialized.")

    completion = hf_client.chat.completions.create(
        model=hf_model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=max_tokens,
        temperature=0.2,
    )

    if not completion.choices:
        return ""

    message_content = completion.choices[0].message.content
    return _hf_content_to_text(message_content)


def _extract_pdf_text(pdf_bytes: bytes) -> str:
    with fitz.open(stream=io.BytesIO(pdf_bytes), filetype="pdf") as doc:
        pages: list[str] = []
        for page in doc:
            page_text = page.get_text().strip()
            if page_text:
                pages.append(page_text)
    return "\n\n".join(pages)


@app.post("/api/summarize")
async def summarize(payload: SummarizeRequest) -> dict:
    text = payload.text.strip()
    LOGGER.info("[Summarize] Request received. provider=%s text_length=%d", AI_PROVIDER, len(text))
    if not text:
        LOGGER.error("[Summarize] Validation failed: empty text")
        raise HTTPException(status_code=400, detail="Text is required.")

    try:
        summary = _generate_text(
            system_prompt="You create concise, accurate summaries.",
            user_prompt=f"Summarize the following text in 5-8 bullet points:\n\n{text}",
            max_tokens=350,
            hf_model=HF_SUMMARY_MODEL,
        )
        if not summary:
            raise ValueError("Empty summary returned.")
        LOGGER.info("[Summarize] Summary generated. summary_length=%d", len(summary))
        return {"summary": summary}
    except Exception as exc:
        LOGGER.exception("[Summarize] Failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Summarization failed: {exc}") from exc


@app.post("/api/explain-code")
async def explain_code(payload: CodeExplainRequest) -> dict:
    code = payload.code.strip()
    LOGGER.info("[CodeExplainer] Request received. provider=%s code_length=%d", AI_PROVIDER, len(code))
    if not code:
        LOGGER.error("[CodeExplainer] Validation failed: empty code")
        raise HTTPException(status_code=400, detail="Code snippet is required.")

    try:
        explanation = _generate_text(
            system_prompt="You explain code clearly for developers and learners.",
            user_prompt=textwrap.dedent(
                f"""
                Explain this code in plain English.
                Include:
                1) What it does
                2) Key logic steps
                3) Potential pitfalls or edge cases

                Code:
                {code}
                """
            ),
            max_tokens=500,
            hf_model=HF_CODE_MODEL,
        )
        if not explanation:
            raise ValueError("Empty explanation returned.")
        LOGGER.info("[CodeExplainer] Explanation generated. explanation_length=%d", len(explanation))
        return {"explanation": explanation}
    except Exception as exc:
        LOGGER.exception("[CodeExplainer] Failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Code explanation failed: {exc}") from exc


@app.post("/api/write-email")
async def write_email(payload: EmailRequest) -> dict:
    bullets = payload.bullets.strip()
    tone = payload.tone.strip().lower()
    LOGGER.info(
        "[EmailWriter] Request received. provider=%s bullets_length=%d tone=%s",
        AI_PROVIDER,
        len(bullets),
        tone,
    )
    if not bullets:
        LOGGER.error("[EmailWriter] Validation failed: empty bullets")
        raise HTTPException(status_code=400, detail="Bullet points are required.")

    allowed_tones = {"formal", "casual", "persuasive"}
    if tone not in allowed_tones:
        LOGGER.error("[EmailWriter] Validation failed: invalid tone=%s", tone)
        raise HTTPException(status_code=400, detail="Tone must be one of: formal, casual, persuasive.")

    try:
        email = _generate_text(
            system_prompt="You are an expert email copywriter.",
            user_prompt=textwrap.dedent(
                f"""
                Write a complete email based on these points.
                Tone: {tone}

                Bullet points:
                {bullets}

                Return:
                - Subject line
                - Greeting
                - Body
                - Sign-off
                """
            ),
            max_tokens=500,
            hf_model=HF_EMAIL_MODEL,
        )
        if not email:
            raise ValueError("Empty email returned.")
        LOGGER.info("[EmailWriter] Email generated. email_length=%d", len(email))
        return {"email": email}
    except Exception as exc:
        LOGGER.exception("[EmailWriter] Failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Email generation failed: {exc}") from exc


@app.post("/api/generate-image")
async def generate_image(payload: ImageRequest) -> dict:
    prompt = payload.prompt.strip()
    LOGGER.info("[ImageGenerator] Request received. provider=%s prompt_length=%d", AI_PROVIDER, len(prompt))
    if not prompt:
        LOGGER.error("[ImageGenerator] Validation failed: empty prompt")
        raise HTTPException(status_code=400, detail="Image prompt is required.")

    try:
        if AI_PROVIDER == "openai":
            if not openai_client:
                raise RuntimeError("OpenAI client is not initialized.")

            image_response = openai_client.images.generate(
                model=OPENAI_IMAGE_MODEL,
                prompt=prompt,
                size="1024x1024",
                quality="standard",
                n=1,
            )
            image_url = image_response.data[0].url if image_response.data else None
            if not image_url:
                raise ValueError("No image URL was returned.")
            LOGGER.info("[ImageGenerator] Image generated successfully via OpenAI")
            return {"image_url": image_url}

        if not hf_client:
            raise RuntimeError("Hugging Face client is not initialized.")

        image = hf_client.text_to_image(prompt=prompt, model=HF_IMAGE_MODEL)
        image_buffer = io.BytesIO()
        image.save(image_buffer, format="PNG")
        image_base64 = base64.b64encode(image_buffer.getvalue()).decode("utf-8")

        LOGGER.info("[ImageGenerator] Image generated successfully via Hugging Face")
        return {"image_base64": f"data:image/png;base64,{image_base64}"}
    except Exception as exc:
        LOGGER.exception("[ImageGenerator] Failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Image generation failed: {exc}") from exc


@app.post("/api/chat-pdf")
async def chat_pdf(
    question: str = Form(...),
    pdf: UploadFile = File(...),
) -> dict:
    LOGGER.info(
        "[PDFChat] Request received. provider=%s filename=%s content_type=%s question_length=%d",
        AI_PROVIDER,
        pdf.filename,
        pdf.content_type,
        len(question),
    )
    if pdf.content_type not in {"application/pdf", "application/octet-stream"}:
        LOGGER.error("[PDFChat] Validation failed: invalid content_type=%s", pdf.content_type)
        raise HTTPException(status_code=400, detail="Please upload a PDF file.")

    try:
        pdf_bytes = await pdf.read()
        if not pdf_bytes:
            LOGGER.error("[PDFChat] Validation failed: uploaded PDF is empty")
            raise HTTPException(status_code=400, detail="Uploaded PDF is empty.")

        pdf_text = _extract_pdf_text(pdf_bytes)
        if not pdf_text.strip():
            LOGGER.error("[PDFChat] Extraction failed: no readable text found")
            raise HTTPException(status_code=400, detail="Could not extract readable text from the PDF.")

        truncated_text = pdf_text[:15000]
        answer = _generate_text(
            system_prompt=(
                "You answer questions only from the provided PDF content. "
                "If the answer is not present, say you cannot find it in the document."
            ),
            user_prompt=textwrap.dedent(
                f"""
                PDF content:
                {truncated_text}

                Question:
                {question}
                """
            ),
            max_tokens=500,
            hf_model=HF_PDF_MODEL,
        )
        if not answer:
            raise ValueError("Empty answer returned.")

        LOGGER.info("[PDFChat] Answer generated. answer_length=%d", len(answer))
        return {
            "answer": answer,
            "note": "Answer generated from extracted PDF text.",
        }
    except HTTPException as exc:
        LOGGER.error("[PDFChat] HTTP error: %s", exc.detail)
        raise
    except Exception as exc:
        LOGGER.exception("[PDFChat] Failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"PDF chat failed: {exc}") from exc
