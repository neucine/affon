#!/bin/sh
set -eu

profile=${1:-cpu}
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cyna=${CYNA_BIN:-cyna}

"$root/scripts/configure-provider.sh" "$profile"

case "$profile" in
  cpu)
    entry=src/main_cpu.cy
    ;;
  macos)
    entry=src/main.cy
    ;;
  linux)
    entry=src/main_linux.cy
    ;;
esac

exec "$cyna" build "$root/$entry" --output "$root/build/affon-$profile"
