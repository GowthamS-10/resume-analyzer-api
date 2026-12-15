# Resume Analyzer API

Upload a fictional resume and a job description to see which required skills appear in the text. The API returns a structured record, a score from 0 to 100, an explanation, token usage and an estimated API charge. The score measures skill mentions. A reviewer must assess proficiency and job fit.

## Architecture

1. FastAPI in `Task16.py` receives JSON, form text or an uploaded file. It checks size, type and text length. PDF extraction uses pypdf.
2. Qwen runs locally through llama.cpp by default. An optional hosted provider uses GPT-5.4 mini. Pydantic validates the model response. A transient model failure normally triggers one retry with a 60-second timeout per attempt.
3. Python checks skill mentions in the source and scores each required skill equally. The score is the rounded percentage of required skills mentioned. An explicit comma-separated `Skills:` line makes the list predictable.
4. Each response has an `X-Request-ID` header. Logs record request IDs, status, timing and attempt outcomes. The demo client saves its two fictional responses locally.

## Windows setup

Use Python 3.11 or later in PowerShell from the repository root. The example was tested with Python 3.15.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

For local inference, extract the [llama.cpp b6000 Windows CPU build](https://github.com/ggml-org/llama.cpp/releases/tag/b6000) into a folder named `llama`, keeping its DLLs alongside `llama-cli.exe`. Download [Qwen2.5 0.5B Instruct Q4_K_M](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) and name the file `model.gguf`. Put the model and the llama folder under the same parent. Set `ANALYZER_WORK` to that parent in `.env`. The default is a models folder in the checkout. An absolute path such as `D:/models` works. The first run may download the tiktoken vocabulary.

```dotenv
ANALYZER_PROVIDER=local
ANALYZER_WORK=../../work
OPENAI_API_KEY=
```

The local demo needs no key. Setting `ANALYZER_PROVIDER=openai` and supplying a private key in `.env` sends resume and job text to OpenAI. Use only authorized data. Keep the key out of Git. Restart after changing settings. The hosted cost estimate uses the standard uncached rates in Task16.py. Local API charges are zero, excluding hardware and electricity.

## Run and verify

Start the API in one terminal.

```powershell
.\.venv\Scripts\python.exe Task16.py
```

Open [Swagger UI](http://127.0.0.1:8016/docs) and check [health](http://127.0.0.1:8016/health). In a second terminal, run the guided client or try the curl example.

```powershell
.\.venv\Scripts\python.exe Task17.py
curl.exe -sS -F "file=@demo-resume.txt" -F "job_description=Data Analyst. Required skills: Python, SQL, Tableau" http://127.0.0.1:8016/analyze
```

The demo checks HTTP 200 for the TXT upload, verifies the score and then checks HTTP 415 for a CSV file. See `Task17-output.json` for the latest run. The API also accepts JSON containing `resume_text` and `job_description`. Use only one resume input per request.

```json
{
  "candidate_name": "Mira Rao",
  "score": 67,
  "skills": ["Python", "SQL", "Excel"],
  "matched_skills": ["Python", "SQL"],
  "missing_skills": ["Tableau"],
  "reasoning": "2 of 3 required skills are mentioned in the resume. Each has equal weight.",
  "model": "Qwen2.5-0.5B-Instruct",
  "token_usage": {"input_tokens": 187, "output_tokens": 36, "total_tokens": 223},
  "estimated_cost_usd": 0.0
}
```

## Tests and evaluation

```powershell
.\.venv\Scripts\python.exe -m pytest test_task16.py -q --cov=Task16 --cov-report=term-missing
.\.venv\Scripts\python.exe evaluate_task16.py
```

The tests mock inference. The evaluation runs two local passes for each prompt over eight fictional samples. It reports raw and filtered skill precision, recall, exact matches and the average absolute score difference. The same samples informed prompt tuning. Use a separate unseen set before relying on those numbers.

## Limits and fairness

- Use UTF-8 TXT or readable, unencrypted PDF up to 2 MiB and 10 PDF pages. OCR is required for scanned pages. Resume limits are 6,000 characters and 2,000 o200k_base tokens. Job descriptions allow 3,000 characters.
- HTTP 413 means the request exceeds a limit, 415 indicates an unsupported format and 422 indicates missing or unreadable input. Model failures can return 502 or 503.
- Keyword matching can miss equivalent terms and count a negated skill. A job title, career break or missing keyword cannot establish a person's ability. Compare results with the original resume and ask about equivalent experience.
- Apply a consistent job-related rubric, review differences in error rates across groups where appropriate, and require human review before any rejection. This local teaching server has no authentication. Keep it on localhost.

## Trainer demo

Follow the [five-minute presentation and Q&A](DEMO.md).
