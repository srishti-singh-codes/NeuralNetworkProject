#!/bin/bash
# Shared helpers for the scripts in this folder. Sourced by them; running it alone does nothing.
#
# The NVIDIA laptop is a Windows machine with Ubuntu inside it (WSL2). We reach Windows over SSH with a dedicated key
# and run Linux commands through `wsl`. One SSH connection is opened and kept in the background for 4 hours
# (a "control connection"); every later command and file copy reuses it, so the laptop is contacted once.
#
# Settings you can override in your shell before running a script:
#   FTA_LAPTOP       user@address of the laptop's Windows side       (default asus@10.0.0.253)
#   FTA_LAPTOP_REPO  the repo on the laptop's Ubuntu side            (default /home/tanush/NeuralNetworkProject)
#   FTA_LAPTOP_JOBS the job folder on the laptop's Ubuntu side      (default /home/tanush/fta_jobs)
#   FTA_LAPTOP_KEY   the private key that the laptop accepts         (default ~/.ssh/fta_winlaptop)

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LAPTOP="${FTA_LAPTOP:-asus@10.0.0.253}"
LAPTOP_REPO="${FTA_LAPTOP_REPO:-/home/tanush/NeuralNetworkProject}"
LAPTOP_JOBS="${FTA_LAPTOP_JOBS:-/home/tanush/fta_jobs}"
KEY="${FTA_LAPTOP_KEY:-$HOME/.ssh/fta_winlaptop}"
CTL="$HOME/.ssh/fta-laptop-%C"
SSH_BASE="ssh -i $KEY -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=8 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -o ControlPath=$CTL"

say()  { printf '\n== %s\n' "$*"; }
fail() { printf '\nSTOPPED: %s\n' "$*" >&2; exit 1; }
ask()  { read -r -p "$1 [y/N] " a; [ "$a" = y ] || [ "$a" = Y ]; }

# Open the connection to the laptop unless one is already open. Safe to call from every script.
laptop_connect() {
  if $SSH_BASE -O check "$LAPTOP" >/dev/null 2>&1; then echo "laptop: already connected"; return 0; fi
  [ -f "$KEY" ] || fail "SSH key $KEY not found. It was created on the project lead's Mac; see leftover/README.md, 'If the laptop cannot be reached'."
  if $SSH_BASE -o ControlMaster=yes -o ControlPersist=4h -fN "$LAPTOP" 2>/dev/null; then
    echo "laptop: connected ($LAPTOP); the connection stays open for 4 hours"
    return 0
  fi
  cat >&2 <<EOF

STOPPED: could not reach the laptop at $LAPTOP.
  1. Is the laptop on, awake and logged in to Windows?
  2. Is it on the same Wi-Fi as this Mac, or is Tailscale running on both?
  3. Did its address change? On the laptop run 'ipconfig' and retry with:  FTA_LAPTOP=asus@<new address> $0
  More in leftover/README.md, 'If the laptop cannot be reached'.
EOF
  exit 1
}

laptop_disconnect() { $SSH_BASE -O exit "$LAPTOP" >/dev/null 2>&1 && echo "laptop: disconnected"; }

# rsync between the Mac and the laptop's Ubuntu side, over the open connection.
laptop_rsync() { rsync --rsync-path="wsl rsync" -e "$SSH_BASE" "$@"; }

# Run a local shell script on the laptop's Ubuntu side (copied over first, so quoting never goes through Windows).
laptop_script() {
  laptop_rsync -a "$1" "$LAPTOP:$LAPTOP_JOBS/" || return 1
  $SSH_BASE "$LAPTOP" "wsl -e bash $LAPTOP_JOBS/$(basename "$1")" 2>&1 | tr -d '\000\r'
  return "${PIPESTATUS[0]}"
}

# Same, for a few lines given on standard input:  laptop_bash <<'EOF' ... EOF
laptop_bash() {
  local f; f="$(mktemp -t fta_remote).sh"; cat > "$f"
  laptop_script "$f"; local rc=$?; rm -f "$f"; return $rc
}

# Copy this Mac's code and configs to the laptop (not outputs, not data). The laptop runs what the Mac has.
laptop_sync_code() {
  say "copying code and configs to the laptop"
  laptop_rsync -a --delete --exclude '__pycache__' "$REPO/src" "$REPO/scripts" "$REPO/configs" "$LAPTOP:$LAPTOP_REPO/" || fail "code copy failed"
  laptop_rsync -a "$REPO/pyproject.toml" "$REPO/uv.lock" "$LAPTOP:$LAPTOP_REPO/" || fail "code copy failed"
}

# Start the laptop's job runner (scripts/laptop_queue.sh) inside tmux unless it is already running.
laptop_ensure_runner() {
  laptop_bash <<EOF
if pgrep -f "scripts/laptop_queue.sh" >/dev/null; then echo "job runner: already running"
else
  mkdir -p $LAPTOP_JOBS/queue $LAPTOP_JOBS/done $LAPTOP_JOBS/failed
  tmux new-session -d -s fta_queue "bash $LAPTOP_REPO/scripts/laptop_queue.sh" && sleep 2
  pgrep -f "scripts/laptop_queue.sh" >/dev/null && echo "job runner: started" || { echo "job runner: FAILED to start"; exit 1; }
fi
EOF
}

# Put a job script from scripts/laptop_jobs/ into the laptop's queue. It starts as soon as the GPU is free.
laptop_enqueue() {
  [ -f "$1" ] || fail "no such job script: $1"
  laptop_rsync -a "$1" "$LAPTOP:$LAPTOP_JOBS/queue/" || fail "could not queue $(basename "$1")"
  echo "queued on the laptop: $(basename "$1")"
}

# One screen of laptop state: runner, queue, last finished jobs, GPU.
laptop_status() {
  laptop_bash <<EOF
echo "runner state : \$(cat $LAPTOP_JOBS/state 2>/dev/null || echo 'no state file (runner never started)')"
echo "waiting jobs : \$(ls $LAPTOP_JOBS/queue 2>/dev/null | tr '\n' ' ')"
echo "failed jobs  : \$(ls $LAPTOP_JOBS/failed 2>/dev/null | tr '\n' ' ')"
echo "last finished:"; tail -3 $LAPTOP_JOBS/history 2>/dev/null | sed 's/^/    /'
echo "GPU          : \$(nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>&1)"
EOF
}

# Block until the laptop's queue is empty and the runner is idle. Ctrl-C is safe: the job keeps running on the laptop.
laptop_wait() {
  say "waiting for the laptop to finish (Ctrl-C is safe; run leftover/01_pull_results.sh later instead)"
  while true; do
    s="$(laptop_bash <<EOF
echo "\$(cat $LAPTOP_JOBS/state 2>/dev/null) | waiting: \$(ls $LAPTOP_JOBS/queue 2>/dev/null | wc -l)"
EOF
)"
    printf '\r%s   ' "$s"
    case "$s" in idle*"waiting: 0"*) echo; return 0;; esac
    sleep 60
  done
}

# Run on this Mac only when no other heavy job of ours is running (one large model in memory at a time).
mac_idle_or_stop() {
  if pgrep -f "python scripts/(run_variant|judge_all|judge|rescore|generate|first_token)\.py" >/dev/null; then
    fail "another model job is already running on this Mac. Wait for it (uv run python scripts/status.py --config configs/level1/pipeline.yaml)."
  fi
}

py() { (cd "$REPO" && uv run --no-sync python "$@"); }

# Run a local shell script on the laptop's Ubuntu side as root (for installing system packages).
laptop_script_root() {
  laptop_rsync -a "$1" "$LAPTOP:$LAPTOP_JOBS/" || return 1
  $SSH_BASE "$LAPTOP" "wsl -u root -e bash $LAPTOP_JOBS/$(basename "$1")" 2>&1 | tr -d '\000\r'
  return "${PIPESTATUS[0]}"
}
