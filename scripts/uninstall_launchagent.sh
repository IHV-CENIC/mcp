#!/usr/bin/env sh
# Uninstall the macOS LaunchAgent created by mcp/scripts/install_launchagent.sh.
#
# Usage:
#   mcp/scripts/uninstall_launchagent.sh
#
# Exit codes:
#   0: LaunchAgent was removed or was already absent.
set -eu

LABEL="com.joeording3.ihv.mcp-ngrok"
PLIST_PATH="$HOME/Library/LaunchAgents/$LABEL.plist"

if [ -f "$PLIST_PATH" ]; then
	# Best-effort bootout handles the common case where the agent is currently loaded, but keep the
	# script idempotent so cleanup still succeeds when launchd already dropped the job.
	launchctl bootout "gui/$(id -u)" "$PLIST_PATH" >/dev/null 2>&1 || true
	rm -f "$PLIST_PATH"
	echo "Removed LaunchAgent: $PLIST_PATH"
else
	echo "No LaunchAgent found at: $PLIST_PATH"
fi