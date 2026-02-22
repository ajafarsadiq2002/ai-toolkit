# AI Content Toolkit

A production-ready FastAPI + vanilla HTML/CSS/JS web app with five AI tools:

- Text Summarizer
- Code Explainer
- Email Writer
- Image Generator
- Chat with PDF (PyMuPDF text extraction + Q&A)

The app supports configurable AI providers with the same API and UI:

- OpenAI (`AI_PROVIDER=openai`)
- Hugging Face (`AI_PROVIDER=huggingface`)

## Project Structure

```text
ai-toolkit/
  main.py
  logger_wrapper.py
  requirements.txt
  README.md
  .env.example
  static/
    index.html
```

## Requirements

- Python 3.10+
- Provider API credentials:
  - OpenAI key for `openai`
  - Hugging Face token for `huggingface`

## Setup

1. Open terminal in the project:

```bash
cd C:\Users\ajsco\Downloads\personal_projects\ai-toolkit
```

2. Create and activate virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Create env file:

```powershell
Copy-Item .env.example .env
```

5. Configure provider in `.env`:

- For OpenAI:
  - `AI_PROVIDER=openai`
  - `OPENAI_API_KEY=...`
- For Hugging Face:
  - `AI_PROVIDER=huggingface`
  - `HF_TOKEN=...`

## Run

```bash
uvicorn main:app --reload --port 8000
```

Open:

- http://127.0.0.1:8000

## Endpoints

- `POST /api/summarize`
  - JSON: `{ "text": "..." }`

- `POST /api/explain-code`
  - JSON: `{ "code": "..." }`

- `POST /api/write-email`
  - JSON: `{ "bullets": "...", "tone": "formal|casual|persuasive" }`

- `POST /api/generate-image`
  - JSON: `{ "prompt": "..." }`
  - Response (OpenAI): `{ "image_url": "..." }`
  - Response (HF): `{ "image_base64": "data:image/png;base64,..." }`

- `POST /api/chat-pdf`
  - multipart form-data fields:
  - `pdf` file
  - `question` text

## Notes

- Endpoint contracts are stable across providers.
- `AI_PROVIDER` controls backend routing, not frontend behavior.
- The image tab supports both URL and base64 image responses.
- Logger writes to rotating file and console via `logger_wrapper.py`.
