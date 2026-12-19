#!/usr/bin/env bash
# Container entrypoint: migrate, seed catalog, collect static, serve.
set -euo pipefail

echo "→ waiting for database…"
python manage.py migrate --noinput

echo "→ seeding model catalog…"
python manage.py seed_models

if [[ "${COLLECT_STATIC:-true}" == "true" ]]; then
  echo "→ collecting static files…"
  python manage.py collectstatic --noinput
fi

if [[ "${DOWNLOAD_DEFAULT_MODELS:-}" != "" ]]; then
  echo "→ pre-downloading models: ${DOWNLOAD_DEFAULT_MODELS}"
  python manage.py download_models --model "${DOWNLOAD_DEFAULT_MODELS}"
fi

echo "→ starting gunicorn on :8000"
exec gunicorn config.wsgi:application \
    --bind 0.0.0.0:8000 \
    --workers "${GUNICORN_WORKERS:-2}" \
    --threads "${GUNICORN_THREADS:-4}" \
    --timeout "${GUNICORN_TIMEOUT:-120}" \
    --access-logfile - \
    --error-logfile -
