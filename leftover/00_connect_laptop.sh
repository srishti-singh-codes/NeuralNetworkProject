#!/bin/bash
# Connect to the NVIDIA laptop (once; later scripts reuse the connection), make sure its job runner is running,
# and print what it is doing. Run this first whenever you want to use the laptop.
#     bash leftover/00_connect_laptop.sh            connect and show status
#     bash leftover/00_connect_laptop.sh --close    close the connection
source "$(dirname "$0")/lib.sh"
if [ "${1:-}" = "--close" ]; then laptop_disconnect || echo "laptop: no open connection"; exit 0; fi
laptop_connect
laptop_ensure_runner || fail "the job runner did not start; see leftover/README.md, 'If the laptop cannot be reached'"
say "laptop status"
laptop_status
