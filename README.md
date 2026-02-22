# AI Content Toolkit

A complete FastAPI + vanilla HTML/CSS/JS web app with five AI tools:

- Text Summarizer
- Code Explainer
- Email Writer
- Image Generator (DALL-E 3)
- Chat with PDF (PyMuPDF text extraction + Q&A)

## Project Structure

```text
ai-toolkit/
  main.py
  requirements.txt
  README.md
  .env.example
  static/
    index.html
```

## Requirements

- Python 3.10+
- OpenAI API key

## Setup

1. Open a terminal in the project folder:

```bash
cd C:\Users\ajsco\Downloads\personal_projects\ai-toolkit
```

2. Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Set your API key:

- Copy `.env.example` to `.env`
- Replace `your-key-here` with your actual key

PowerShell example:

```powershell
Copy-Item .env.example .env
```

## Run

Start the server with:

```bash
uvicorn main:app --reload --port 8000
```

Then open:

- http://127.0.0.1:8000

## API Endpoints

- `POST /api/summarize`
  - JSON body: `{ "text": "..." }`

- `POST /api/explain-code`
  - JSON body: `{ "code": "..." }`

- `POST /api/write-email`
  - JSON body: `{ "bullets": "...", "tone": "formal|casual|persuasive" }`

- `POST /api/generate-image`
  - JSON body: `{ "prompt": "..." }`

- `POST /api/chat-pdf`
  - `multipart/form-data`
  - fields: `pdf` (file), `question` (text)

## Notes

- `OPENAI_API_KEY` is read from environment variables (via `.env`).
- Frontend is a single `static/index.html` with embedded CSS/JS.
- If an endpoint fails, the UI displays API error details.
- PDF answers are generated from extracted text and may be truncated for token safety.
