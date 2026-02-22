import io
import os
import textwrap
from typing import Optional

import fitz
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from openai import OpenAI

from logger_wrapper import LOGGER

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("OPENAI_API_KEY is not set. Add it to your environment variables.")

client = OpenAI(api_key=OPENAI_API_KEY)

app = FastAPI(title="AI Content Toolkit", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")


@app.on_event("startup")
async def on_startup() -> None:
    LOGGER.info("[App] AI Content Toolkit startup complete")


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


def _extract_pdf_text(pdf_bytes: bytes) -> str:
    with fitz.open(stream=io.BytesIO(pdf_bytes), filetype="pdf") as doc:
        pages: list[str] = []
        for page in doc:
            page_text = page.get_text().strip()
            if page_text:
                pages.append(page_text)
    return "\n\n".join(pages)


@app.post("/api/summarize")
async def summarize(payload: dict) -> dict:
    text = (payload.get("text") or "").strip()
    LOGGER.info("[Summarize] Request received. text_length=%d", len(text))
    if not text:
        LOGGER.error("[Summarize] Validation failed: empty text")
        raise HTTPException(status_code=400, detail="Text is required.")

    try:
        response = client.responses.create(
            model="gpt-4o-mini",
            input=[
                {
                    "role": "system",
                    "content": "You create concise, accurate summaries.",
                },
                {
                    "role": "user",
                    "content": f"Summarize the following text in 5-8 bullet points:\n\n{text}",
                },
            ],
            max_output_tokens=350,
        )
        summary = _response_text(response)
        if not summary:
            raise ValueError("Empty summary returned.")
        LOGGER.info("[Summarize] Summary generated. summary_length=%d", len(summary))
        return {"summary": summary}
    except Exception as exc:
        LOGGER.exception("[Summarize] Failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Summarization failed: {exc}") from exc


@app.post("/api/explain-code")
async def explain_code(payload: dict) -> dict:
    code = (payload.get("code") or "").strip()
    LOGGER.info("[CodeExplainer] Request received. code_length=%d", len(code))
    if not code:
        LOGGER.error("[CodeExplainer] Validation failed: empty code")
        raise HTTPException(status_code=400, detail="Code snippet is required.")

    try:
        response = client.responses.create(
            model="gpt-4o-mini",
            input=[
                {
                    "role": "system",
                    "content": "You explain code clearly for developers and learners.",
                },
                {
                    "role": "user",
                    "content": textwrap.dedent(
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
                },
            ],
            max_output_tokens=500,
        )
        explanation = _response_text(response)
        if not explanation:
            raise ValueError("Empty explanation returned.")
        LOGGER.info("[CodeExplainer] Explanation generated. explanation_length=%d", len(explanation))
        return {"explanation": explanation}
    except Exception as exc:
        LOGGER.exception("[CodeExplainer] Failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Code explanation failed: {exc}") from exc


@app.post("/api/write-email")
async def write_email(payload: dict) -> dict:
    bullets = (payload.get("bullets") or "").strip()
    tone = (payload.get("tone") or "formal").strip().lower()
    LOGGER.info("[EmailWriter] Request received. bullets_length=%d tone=%s", len(bullets), tone)
    if not bullets:
        LOGGER.error("[EmailWriter] Validation failed: empty bullets")
        raise HTTPException(status_code=400, detail="Bullet points are required.")

    allowed_tones = {"formal", "casual", "persuasive"}
    if tone not in allowed_tones:
        LOGGER.error("[EmailWriter] Validation failed: invalid tone=%s", tone)
        raise HTTPException(status_code=400, detail="Tone must be one of: formal, casual, persuasive.")

    try:
        response = client.responses.create(
            model="gpt-4o-mini",
            input=[
                {
                    "role": "system",
                    "content": "You are an expert email copywriter.",
                },
                {
                    "role": "user",
                    "content": textwrap.dedent(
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
                },
            ],
            max_output_tokens=500,
        )
        email = _response_text(response)
        if not email:
            raise ValueError("Empty email returned.")
        LOGGER.info("[EmailWriter] Email generated. email_length=%d", len(email))
        return {"email": email}
    except Exception as exc:
        LOGGER.exception("[EmailWriter] Failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Email generation failed: {exc}") from exc


@app.post("/api/generate-image")
async def generate_image(payload: dict) -> dict:
    prompt = (payload.get("prompt") or "").strip()
    LOGGER.info("[ImageGenerator] Request received. prompt_length=%d", len(prompt))
    if not prompt:
        LOGGER.error("[ImageGenerator] Validation failed: empty prompt")
        raise HTTPException(status_code=400, detail="Image prompt is required.")

    try:
        image_response = client.images.generate(
            model="dall-e-3",
            prompt=prompt,
            size="1024x1024",
            quality="standard",
            n=1,
        )
        image_url = image_response.data[0].url if image_response.data else None
        if not image_url:
            raise ValueError("No image URL was returned.")
        LOGGER.info("[ImageGenerator] Image generated successfully")
        return {"image_url": image_url}
    except Exception as exc:
        LOGGER.exception("[ImageGenerator] Failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Image generation failed: {exc}") from exc


@app.post("/api/chat-pdf")
async def chat_pdf(
    question: str = Form(...),
    pdf: UploadFile = File(...),
) -> dict:
    LOGGER.info(
        "[PDFChat] Request received. filename=%s content_type=%s question_length=%d",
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

        response = client.responses.create(
            model="gpt-4o-mini",
            input=[
                {
                    "role": "system",
                    "content": (
                        "You answer questions only from the provided PDF content. "
                        "If the answer is not present, say you cannot find it in the document."
                    ),
                },
                {
                    "role": "user",
                    "content": textwrap.dedent(
                        f"""
                        PDF content:
                        {truncated_text}

                        Question:
                        {question}
                        """
                    ),
                },
            ],
            max_output_tokens=500,
        )
        answer = _response_text(response)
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
