#!/usr/bin/env bash
set -euo pipefail

API_HOST="${API_HOST:-127.0.0.1}"
API_PORT="${API_PORT:-8000}"
UI_PORT="${PORT:-7860}"
export API_URL="${API_URL:-http://127.0.0.1:${API_PORT}}"
export ARTIFACTS_DIR="${ARTIFACTS_DIR:-/app/artifacts}"

echo "[start] Verifying runtime artifacts in ${ARTIFACTS_DIR}..."
python scripts/download_artifacts.py --artifacts-dir "${ARTIFACTS_DIR}"

API_PID=""
UI_PID=""

cleanup() {
    echo "[start] Shutting down services..."
    if [[ -n "${UI_PID}" ]] && kill -0 "${UI_PID}" 2>/dev/null; then
        kill -TERM "${UI_PID}" 2>/dev/null || true
    fi
    if [[ -n "${API_PID}" ]] && kill -0 "${API_PID}" 2>/dev/null; then
        kill -TERM "${API_PID}" 2>/dev/null || true
    fi
    wait 2>/dev/null || true
}

trap cleanup SIGTERM SIGINT EXIT

echo "[start] Launching FastAPI on ${API_HOST}:${API_PORT}..."
uvicorn backend.main:app \
    --host "${API_HOST}" \
    --port "${API_PORT}" \
    --log-level info &
API_PID=$!

echo "[start] Waiting for FastAPI health check..."
READY=0
for _ in $(seq 1 60); do
    if ! kill -0 "${API_PID}" 2>/dev/null; then
        echo "[start] ERROR: FastAPI process exited unexpectedly during startup." >&2
        exit 1
    fi
    if curl -fsS "http://127.0.0.1:${API_PORT}/" > /dev/null 2>&1; then
        READY=1
        break
    fi
    sleep 1
done

if [[ "${READY}" -ne 1 ]]; then
    echo "[start] ERROR: FastAPI failed health check within 60 seconds." >&2
    exit 1
fi

echo "[start] FastAPI is healthy. Launching Streamlit on 0.0.0.0:${UI_PORT}..."
streamlit run app.py \
    --server.address 0.0.0.0 \
    --server.port "${UI_PORT}" \
    --server.headless true \
    --server.enableCORS false \
    --server.enableXsrfProtection false \
    --browser.gatherUsageStats false &
UI_PID=$!

# Exit if either process stops so Docker/HF Spaces can restart cleanly
set +e
wait -n "${API_PID}" "${UI_PID}"
EXIT_CODE=$?
set -e

echo "[start] A service exited with code ${EXIT_CODE}." >&2
exit "${EXIT_CODE}"
