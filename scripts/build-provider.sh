#!/bin/sh
set -eu

profile=${1:-$(uname -s | tr '[:upper:]' '[:lower:]')}
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cyna=${CYNA_BIN:-cyna}

"$root/scripts/configure-provider.sh" "$profile"

case "$profile" in
  cpu|windows)
    entry=src/main_cpu.cy
    ;;
  macos|darwin)
    entry=src/main.cy
    ;;
  linux)
    entry=src/main_linux.cy
    ;;
  *) echo "unsupported build platform: $profile" >&2; exit 2 ;;
esac

exec "$cyna" build "$root/$entry" --output "$root/build/affon-$profile"
