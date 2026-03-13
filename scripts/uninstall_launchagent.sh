#!/usr/bin/env sh
# Uninstall the macOS LaunchAgent created by mcp/scripts/install_launchagent.sh.
#
# Usage:
#   mcp/scripts/uninstall_launchagent.sh
set -eu

LABEL="com.joeording3.ihv.mcp-ngrok"
PLIST_PATH="$HOME/Library/LaunchAgents/$LABEL.plist"

if [ -f "$PLIST_PATH" ]; then
	launchctl bootout "gui/$(id -u)" "$PLIST_PATH" >/dev/null 2>&1 || true
	rm -f "$PLIST_PATH"
	echo "Removed LaunchAgent: $PLIST_PATH"
else
	echo "No LaunchAgent found at: $PLIST_PATH"
fi