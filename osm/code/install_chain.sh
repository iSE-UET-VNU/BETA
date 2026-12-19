#!/bin/bash
# Start the BETA-OSM overnight chain as a launchd job (restarts by itself if it crashes; caffeinate keeps the Mac awake on power).
# Run from kaggle_runs_osm:   bash kb/osm/install_chain.sh <account> [<account> ...]
# Optional: PER_ACCOUNT=2 (default)   Remove:  bash kb/osm/install_chain.sh --remove
set -euo pipefail
cd "$(dirname "$0")/../.."
DIR="$PWD"
LABEL="local.beta-osm-chain"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
if [ "${1:-}" = "--remove" ]; then
  launchctl unload "$PLIST" 2>/dev/null || true; rm -f "$PLIST"; echo "removed $LABEL (Kaggle notebooks keep running)"; exit 0
fi
[ $# -ge 1 ] || { echo "usage: bash kb/osm/install_chain.sh <account> [<account> ...]"; exit 1; }
[ -f scheduler.py ] && [ -f plan_osm_step1.json ] && [ -f kb/osm/chain_osm.py ] || { echo "run this inside kaggle_runs_osm after unzipping the kit"; exit 1; }
case "$DIR" in */kaggle_runs) echo "this is kaggle_runs itself; use the copy kaggle_runs_osm so the OHS3 scheduler is not touched"; exit 1;; esac
PY="$(command -v python3)"
"$PY" -c "import requests" 2>/dev/null || echo "warning: $PY cannot import requests; use the same python3 you run scheduler.py with"
ACC=""; for a in "$@"; do ACC="$ACC<string>$a</string>"; done
mkdir -p "$HOME/Library/LaunchAgents"
cat > "$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
 <key>Label</key><string>$LABEL</string>
 <key>ProgramArguments</key><array>
  <string>/usr/bin/caffeinate</string><string>-i</string><string>-s</string>
  <string>$PY</string><string>-I</string><string>$DIR/kb/osm/chain_osm.py</string>
  <string>--per-account</string><string>${PER_ACCOUNT:-2}</string><string>--accounts</string>$ACC
 </array>
 <key>WorkingDirectory</key><string>$DIR</string>
 <key>EnvironmentVariables</key><dict><key>PATH</key><string>$(dirname "$PY"):/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin</string></dict>
 <key>RunAtLoad</key><true/>
 <key>KeepAlive</key><dict><key>SuccessfulExit</key><false/></dict>
 <key>ThrottleInterval</key><integer>60</integer>
 <key>StandardOutPath</key><string>$DIR/chain.out</string>
 <key>StandardErrorPath</key><string>$DIR/chain.out</string>
</dict></plist>
EOF
launchctl unload "$PLIST" 2>/dev/null || true
launchctl load "$PLIST"
echo "loaded $LABEL; checking it started ..."
sleep 20
if grep -q "chain start" chain.log 2>/dev/null; then
  echo "OK: the chain is running."; cat CHAIN_STATUS.txt 2>/dev/null || true
else
  echo "The chain did not start under launchd. Last lines of chain.out:"; tail -5 chain.out 2>/dev/null || true
  echo "If it says 'Operation not permitted', macOS is blocking background access to this folder (Desktop/Documents)."
  echo "Then run it in this Terminal instead and leave the window open:"
  echo "  bash kb/osm/install_chain.sh --remove"
  echo "  nohup caffeinate -i -s $PY -I kb/osm/chain_osm.py --per-account ${PER_ACCOUNT:-2} --accounts $* > chain.out 2>&1 &"
fi
