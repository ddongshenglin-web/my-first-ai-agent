# My AI Agent

A mobile-friendly public AI chat website powered by the OpenAI API.

## Run locally / in Codespaces

```bash
python -m pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```

Set `OPENAI_API_KEY` as an environment variable or Codespaces secret. Never put the real key in frontend files or commit it to Git.

## Deploy

This repository includes `render.yaml` for Render. Create a new Web Service from this repository, then add `OPENAI_API_KEY` in the service's Environment settings. Keep the repository private if desired.

The starter includes basic per-IP rate limiting. For a public production service, add stronger abuse protection, authentication or CAPTCHA, persistent rate limiting, and usage/budget alerts before sharing widely.
