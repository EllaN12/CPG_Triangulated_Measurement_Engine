# Cloud Run image for the scenario planner + measurement agent.
#
# What ships: the app, the agent, config, and the 38KB certified marts.
# What does NOT ship: the 713MB Instacart source, the 65MB generated panel, the .venv,
# the modelling stack, and models/ itself. The container serves a certified result; it
# does not compute one. That is the same contract the agent's grounded tools follow, so
# the image is small because the architecture is, not because anything was stripped.

FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependencies first, so layer caching survives application edits.
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

COPY config.py .
COPY app/ ./app/
COPY agent/ ./agent/
# The certified artefact. Everything the page shows is read from this file; if it is
# missing the app says so and stops rather than rendering an empty dashboard.
COPY outputs/measurement_marts.json ./outputs/

# Cloud Run injects PORT and expects the container to listen on it. Hardcoding 8501 is
# the single most common reason a Streamlit revision comes up unhealthy.
ENV PORT=8080
EXPOSE 8080

# CORS and XSRF are disabled because Cloud Run terminates TLS at its own proxy; leaving
# them on makes Streamlit reject its own websocket upgrade and the page renders blank.
# Acceptable here: the app is read-only and has no form that mutates server state. The
# one input that carries a secret — the Gemini key — stays in the browser session and is
# never written or logged.
CMD streamlit run app/streamlit_app.py \
    --server.port=${PORT} \
    --server.address=0.0.0.0 \
    --server.headless=true \
    --server.enableCORS=false \
    --server.enableXsrfProtection=false \
    --browser.gatherUsageStats=false
