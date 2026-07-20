#!/usr/bin/env sh
# Install a macOS LaunchAgent to start the MCP server + ngrok tunnel on login.
#
# What it does:
# - Writes a plist under ~/Library/LaunchAgents.
# - Points the agent at the repo's absolute mcp/scripts/macos_bootstrap.sh path.
# - Bootstraps/enables/kickstarts the agent via launchctl.
#
# Usage:
#   mcp/scripts/install_launchagent.sh
#
# Requirements:
#   The repository virtualenv must exist at .venv/bin/python before installation.
#
# Exit codes:
#   1: The repository virtualenv is unavailable, or launchctl/filesystem setup failed.
set -eu

LABEL="com.joeording3.ihv.mcp-ngrok"
REPO_ROOT=$(CDPATH='' cd -- "$(dirname -- "$0")/../.." && pwd)
PY="$REPO_ROOT/.venv/bin/python"
AGENTS_DIR="$HOME/Library/LaunchAgents"
PLIST_PATH="$AGENTS_DIR/$LABEL.plist"
LOG_DIR="$HOME/Library/Logs/ihv"

if [ ! -x "$PY" ]; then
	echo "Missing MCP virtualenv interpreter: $PY" >&2
	echo "Create the repository virtualenv and install requirements before installing the LaunchAgent." >&2
	exit 1
fi

mkdir -p "$AGENTS_DIR" "$LOG_DIR"

# Template the absolute repo path into the plist so the installed LaunchAgent does not depend on
# its caller's working directory or on sibling scripts being copied into ~/Library/LaunchAgents.
cat >"$PLIST_PATH" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
  <dict>
    <key>Label</key>
    <string>$LABEL</string>

    <key>ProgramArguments</key>
    <array>
      <string>/bin/sh</string>
      <string>$REPO_ROOT/mcp/scripts/macos_bootstrap.sh</string>
    </array>

    <key>WorkingDirectory</key>
    <string>$REPO_ROOT</string>

    <key>RunAtLoad</key>
    <true/>

    <key>KeepAlive</key>
    <true/>

    <key>StandardOutPath</key>
    <string>$LOG_DIR/ihv-mcp-ngrok.out.log</string>

    <key>StandardErrorPath</key>
    <string>$LOG_DIR/ihv-mcp-ngrok.err.log</string>
  </dict>
</plist>
EOF

# Replace any prior copy first so repeated installs update the existing LaunchAgent in place.
launchctl bootout "gui/$(id -u)" "$PLIST_PATH" >/dev/null 2>&1 || true
launchctl bootstrap "gui/$(id -u)" "$PLIST_PATH"
launchctl enable "gui/$(id -u)/$LABEL" >/dev/null 2>&1 || true
launchctl kickstart -k "gui/$(id -u)/$LABEL" >/dev/null 2>&1 || true

echo "Installed LaunchAgent: $PLIST_PATH"
echo "Logs: $LOG_DIR"
