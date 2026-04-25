# ML Model Training Dashboard

Production-ready Flask service for dataset upload, model training, evaluation visualization, and downloadable artifacts.

## What Is Production-Ready Here

- Environment-driven config (`SECRET_KEY`, DB, SMTP, upload limits)
- WSGI deployment entrypoint (`wsgi.py` + Gunicorn)
- Reverse-proxy support (`ProxyFix`)
- CSRF protection for POST forms
- Secure session-cookie defaults
- Health endpoint: `GET /health`
- Rotating file logs + stdout logging
- Containerization support (`Dockerfile`, `.dockerignore`)

## Quick Start (Local)

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Configure environment:
   - Copy `.env.example` values into your environment.
   - At minimum set `SECRET_KEY`.
3. Optional bootstrap admin user:
   - Set `ADMIN_USERNAME` and `ADMIN_PASSWORD`.
4. Run:
   ```bash
   python app.py
   ```

## Production Deployment

Run with Gunicorn:

```bash
gunicorn --bind 0.0.0.0:5000 --workers 2 --threads 4 --timeout 120 wsgi:app
```

## Docker Deployment

```bash
docker build -t ml-model-training-dashboard .
docker run -p 5000:5000 --env-file .env ml-model-training-dashboard
```

## Required/Important Environment Variables

- `SECRET_KEY`: strong random secret
- `DATABASE_URL`: SQLAlchemy DB URL (default SQLite local file)
- `ADMIN_USERNAME`, `ADMIN_PASSWORD`: optional bootstrap admin credentials
- `ALLOW_SELF_REGISTRATION`: allow/disallow new user registration
- `MAX_CONTENT_LENGTH_MB`: max upload size
- `SESSION_COOKIE_SECURE`: `true` in HTTPS production
- `MAIL_SERVER`, `MAIL_USERNAME`, `MAIL_PASSWORD`: required to email reports

## API

- `POST /api/train` (multipart/form-data)
  - `dataset` (CSV, required)
  - `model_type` (required)
  - `test_size` (optional, 0.1-0.5)
  - `test_data` (optional CSV)

## Health Check

- `GET /health` returns service status.
