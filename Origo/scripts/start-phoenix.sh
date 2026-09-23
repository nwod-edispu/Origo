#!/usr/bin/env bash
# Campus/offline Linux: local Phoenix; SynbioForge sends traces over HTTP.
# Do not use --read-only for trace collection: POST /v1/traces returns 403.

set -euo pipefail

export PHOENIX_HOST="${PHOENIX_HOST:-127.0.0.1}"
export PHOENIX_PORT="${PHOENIX_PORT:-6006}"
export PHOENIX_GRPC_PORT="${PHOENIX_GRPC_PORT:-4317}"
# Air-gapped: avoid loading external resources (e.g. Google Fonts)
export PHOENIX_ALLOW_EXTERNAL_RESOURCES="${PHOENIX_ALLOW_EXTERNAL_RESOURCES:-false}"
# Local dev: auth off by default; if auth is on, also export PHOENIX_API_KEY in terminal 2
export PHOENIX_ENABLE_AUTH="${PHOENIX_ENABLE_AUTH:-false}"

echo "[Phoenix] HTTP UI + traces: http://${PHOENIX_HOST}:${PHOENIX_PORT}"
echo "[Phoenix] OTLP HTTP endpoint: http://${PHOENIX_HOST}:${PHOENIX_PORT}/v1/traces"
echo "[Phoenix] gRPC port: ${PHOENIX_GRPC_PORT} (see IPv6 notes below if startup fails)"

if [[ "${1:-}" == "--read-only" ]]; then
  echo "[Phoenix] WARNING: --read-only is UI-only; trace ingestion returns 403" >&2
  exec python -m phoenix.server.main serve --read-only --host "$PHOENIX_HOST" --port "$PHOENIX_PORT"
fi

# If you see "Failed to bind [::]:4317", enable loopback IPv6 and retry:
#   sudo sysctl -w net.ipv6.conf.all.disable_ipv6=0
#   sudo sysctl -w net.ipv6.conf.lo.disable_ipv6=0
# Or use another port: PHOENIX_GRPC_PORT=4318 bash scripts/start-phoenix.sh
exec python -m phoenix.server.main serve \
  --host "$PHOENIX_HOST" \
  --port "$PHOENIX_PORT" \
  --grpc-port "$PHOENIX_GRPC_PORT"
