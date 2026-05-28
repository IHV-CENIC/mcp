#!/usr/bin/env sh
# Start an ngrok tunnel pointing at the local MCP server.
#
# Usage:
#   mcp/scripts/ngrok_tunnel.sh [port]
#
# Args:
#   port: Optional local MCP port to expose through ngrok (default: 9291).
#
# Exit codes:
#   1: ngrok is not installed or the ngrok process exits non-zero.
#
# Notes:
# - This expects ngrok to be installed and configured (auth token, etc.).
# - The MCP server uses SSE at `/sse/`, so external clients should target that path on the
#   printed ngrok URL.
set -eu

PORT="${1:-9291}"

if ! command -v ngrok >/dev/null 2>&1; then
	echo "ngrok is not installed or not on PATH." >&2
	echo "Install it from https://ngrok.com/download (or via your package manager)." >&2
	exit 1
fi

echo "Starting ngrok tunnel to localhost:${PORT} ..."
# Keep the reminder explicit because ngrok prints only the base hostname while MCP clients need
# the SSE endpoint path.
echo "When ngrok prints a URL, use: https://<domain>/sse"

ngrok http "127.0.0.1:${PORT}"