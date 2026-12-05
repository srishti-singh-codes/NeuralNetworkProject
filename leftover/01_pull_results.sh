#!/bin/bash
# Copy what the laptop has produced back to this Mac. Connects first if needed. Safe to run at any time and as often
# as you like: it only adds or updates files under outputs/ on the Mac and never deletes anything.
#     bash leftover/01_pull_results.sh              copy
#     bash leftover/01_pull_results.sh --dry-run    only list what would be copied
#
# What is copied: every finished run folder of the Mistral variants (outputs/mistral7b-*/, without the laptop's
# half-finished batches under _partial/) and the laptop's job logs (into outputs/logs/laptop/).
# These files contain model answers to harmful prompts. They stay under outputs/, which git ignores. Never upload them.
source "$(dirname "$0")/lib.sh"
DRY=""; [ "${1:-}" = "--dry-run" ] && DRY="--dry-run"
laptop_connect
say "laptop status"
laptop_status
say "copying run folders from the laptop $DRY"
mkdir -p "$REPO/outputs/logs/laptop"
laptop_rsync -a $DRY --itemize-changes --exclude '_partial' --include 'mistral7b-*/***' --exclude '*' \
  "$LAPTOP:$LAPTOP_REPO/outputs/" "$REPO/outputs/" | grep -v '/$' | awk '{print "  " $2}' | tail -40
[ "${PIPESTATUS[0]}" = 0 ] || fail "copy failed part-way; run the script again (it continues where it stopped)"
laptop_rsync -a $DRY "$LAPTOP:$LAPTOP_REPO/outputs/logs/" "$REPO/outputs/logs/laptop/" || echo "(logs not copied)"
say "what this Mac now has for each Mistral variant"
cd "$REPO" || exit 1
for d in outputs/mistral7b-*/na/*/; do
  v=$(echo "$d" | cut -d/ -f2)
  g=no; [ -f "$d/generations.jsonl" ] && g="$(wc -l < "$d/generations.jsonl" | tr -d ' ') answers"
  j=""; for x in wildguard llamaguard; do [ -f "$d/labels.$x.jsonl" ] && j="$j $x"; done
  printf '  %-34s %-13s judged by:%s\n' "$v" "$g" "${j:- nobody yet}"
done
echo
echo "Next: bash leftover/02_judge_and_rebuild.sh   (labels new answers on this Mac and rebuilds every table and figure)"
