#!/usr/bin/env bash
# [WIN / Git Bash] Record one experiment command, including failures.
set -eu
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
if [[ $# != 3 || ! $1 =~ ^[a-zA-Z0-9._-]+$ ]]; then
    echo "Usage: bash scripts/record.sh EXP_ID WIN|VM|BOARD 'command'" >&2
    exit 2
fi
exp=$1 env=$2 cmd=$3
cd "$PROJECT_ROOT"
case "$env" in
    WIN) run=(bash -o pipefail -c "$cmd") ;;
    VM) run=(ssh -o BatchMode=yes "$VM_SSH" "cd '$VM_DIR' && { $cmd
}") ;;
    BOARD) run=(ssh -o BatchMode=yes "$BOARD_SSH" "cd '$BOARD_DIR' && { $cmd
}") ;;
    *) echo "Unknown environment: $env" >&2; exit 2 ;;
esac
log=docs/commands.md
printf '\n### %s | %s | %s\n\n```sh\n%s\n```\n' \
    "$(date -u '+%FT%TZ')" "$exp" "$env" "$cmd" >> "$log"
rc=0
"${run[@]}" || rc=$?
printf '\nExit: `%d`\n' "$rc" >> "$log"
exit "$rc"
