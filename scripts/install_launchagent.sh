#!/usr/bin/env sh
# Install a macOS LaunchAgent to start the MCP server + ngrok tunnel on login.
#
# What it does:
# - Writes a plist under ~/Library/LaunchAgents.
# - Points the agent at mcp/scripts/macos_bootstrap.sh.
# - Bootstraps/enables/kickstarts the agent via launchctl.
#
# Usage:
#   mcp/scripts/install_launchagent.sh
set -eu

LABEL="com.joeording3.ihv.mcp-ngrok"
REPO_ROOT=$(CDPATH='' cd -- "$(dirname -- "$0")/../.." && pwd)
AGENTS_DIR="$HOME/Library/LaunchAgents"
PLIST_PATH="$AGENTS_DIR/$LABEL.plist"
LOG_DIR="$HOME/Library/Logs/ihv"

mkdir -p "$AGENTS_DIR" "$LOG_DIR"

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

# (Re)load it.
launchctl bootout "gui/$(id -u)" "$PLIST_PATH" >/dev/null 2>&1 || true
launchctl bootstrap "gui/$(id -u)" "$PLIST_PATH"
launchctl enable "gui/$(id -u)/$LABEL" >/dev/null 2>&1 || true
launchctl kickstart -k "gui/$(id -u)/$LABEL" >/dev/null 2>&1 || true

echo "Installed LaunchAgent: $PLIST_PATH"
echo "Logs: $LOG_DIR"