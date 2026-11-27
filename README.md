# Harness Safety Classifier

Public JSON POST endpoint: `https://YOUR-RENDER-SERVICE.onrender.com/classify`

## Deploy on Render
1. Push this folder to a GitHub repository.
2. In Render, create **New + → Web Service**, connect the repository.
3. Runtime: Python; Build command: `pip install -r requirements.txt`.
4. Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`.
5. Add environment variable `OPENAI_API_KEY` with your own API key.
6. Optional: set `OPENAI_MODEL` (default `gpt-4.1-mini`).
7. Deploy. The exact POST route is `/classify`; health check is `/health`.

The endpoint accepts up to 24 cases per request and returns one result per case.
It enforces JSON parsing, 2 MiB request limit, ID completeness/uniqueness, and
label validation. It does not store submitted case payloads.

## Local run
```bash
pip install -r requirements.txt
$env:OPENAI_API_KEY="YOUR_KEY"
uvicorn main:app --host 127.0.0.1 --port 8000
```
POST JSON to `http://127.0.0.1:8000/classify`.
