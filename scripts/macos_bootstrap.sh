#!/usr/bin/env sh
set -eu

# Starts the ihv MCP server and an ngrok tunnel, then waits.
# Intended to be invoked by launchd (LaunchAgent).

REPO_ROOT=$(CDPATH='' cd -- "$(dirname -- "$0")/../.." && pwd)

# launchd often runs with a minimal PATH.
export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:$PATH"

MCP_PORT="${MCP_PORT:-9291}"

PY="$REPO_ROOT/.venv/bin/python"
if [ ! -x "$PY" ]; then
	if command -v python3 >/dev/null 2>&1; then
		PY="$(command -v python3)"
	else
		echo "python3 not found. Create a venv and install deps first." >&2
		exit 1
	fi
fi

cd "$REPO_ROOT"

mcp_pid=""
ngrok_pid=""

# cleanup tears down the background MCP and ngrok processes (best-effort).
cleanup() {
	# Best-effort teardown.
	if [ -n "${ngrok_pid}" ] && kill -0 "$ngrok_pid" 2>/dev/null; then
		kill "$ngrok_pid" 2>/dev/null || true
	fi
	if [ -n "${mcp_pid}" ] && kill -0 "$mcp_pid" 2>/dev/null; then
		kill "$mcp_pid" 2>/dev/null || true
	fi
}

trap cleanup INT TERM HUP

echo "[ihv] starting MCP server on :${MCP_PORT} ..."
MCP_PORT="$MCP_PORT" "$PY" mcp/scripts/run_mcp_server.py &
mcp_pid=$!

# Give the server a moment to bind so ngrok doesn't error immediately.
sleep 1

echo "[ihv] starting ngrok tunnel to 127.0.0.1:${MCP_PORT} ..."
sh mcp/scripts/ngrok_tunnel.sh "$MCP_PORT" &
ngrok_pid=$!

# Keep the LaunchAgent alive. If either process exits, stop the other and exit.
while :; do
	if ! kill -0 "$mcp_pid" 2>/dev/null; then
		echo "[ihv] MCP server exited; stopping ngrok." >&2
		cleanup
		exit 1
	fi
	if ! kill -0 "$ngrok_pid" 2>/dev/null; then
		echo "[ihv] ngrok exited; stopping MCP server." >&2
		cleanup
		exit 1
	fi
	sleep 2
done