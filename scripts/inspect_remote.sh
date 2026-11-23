#!/usr/bin/env bash
# Stream the inventory program over SSH; leave no program or report on the host.
set -euo pipefail

if (( $# > 2 )); then
    printf 'Usage: bash scripts/inspect_remote.sh [user@host] [identity-file]\n' >&2
    exit 2
fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
target=${1:-ubuntu@202.181.159.241}
identity=${2:-${HOME}/.ssh/snet-cluster}

if [[ ! -r "$identity" ]]; then
    printf 'Cannot read SSH identity: %s\n' "$identity" >&2
    exit 2
fi

exec ssh -T -i "$identity" \
    -o IdentitiesOnly=yes \
    -o BatchMode=yes \
    -o StrictHostKeyChecking=yes \
    -o ConnectTimeout=15 \
    -o ServerAliveInterval=15 \
    -o ServerAliveCountMax=2 \
    "$target" 'PYTHONDONTWRITEBYTECODE=1 python3 -' \
    < "$script_dir/inspect_host.py"
