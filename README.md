# poc48 - Document Q&A

Ask questions about your PDF, DOCX and TXT files. Answers cite the page they came from and
suggest 2-3 follow-up questions. Uses Gemini for search and Groq for answers.

## Setup (once)

Run from the project root (`poc48_final`):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Open `.env` and fill in `GEMINI_API_KEY` and `GROQ_API_KEY`. Do not share this file.

## Add documents

Put PDF, DOCX or TXT files in `data/uploads`. The repo includes only two small sample PDFs; the
race guides used in testing are not included. Download them from each race's pre-race info page on
ironman.com (for example https://www.ironman.com/races/im703-goa/pre-race-info). For a new race guide, add one line to
`EVENT_NAMES` in `backend/app/generator.py`, mapping the file name (lowercase) to the event name.
Files with "rule" in the name are treated as shared rules for all events.

## Build the index (after adding or changing documents)

```powershell
python backend\app\extractor.py
python backend\app\chunker.py
python backend\app\embedder.py
```

The embedder caches results, so re-runs only pay for new text.

## Check the code (no API keys needed)

```powershell
python backend\tests\test_pipeline.py
```

## Ask questions

Terminal:

```powershell
python backend\app\generator.py
```

Web page:

```powershell
uvicorn api:app --app-dir backend\app --reload
```

Then open http://127.0.0.1:8000

## Notes

- Groq's free tier allows 8,000 tokens per minute. Wait about 45 seconds between questions
  when testing many in a row.
- Answerable questions use 1 Groq call. If the small chunks are not enough, a second call
  uses the larger parent chunks (`PARENT_FALLBACK` in `generator.py`).
- Settings (models, limits, reasoning effort) are in `backend/app/common.py` and
  `backend/app/generator.py`.
