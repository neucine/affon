#!/bin/sh
set -eu

requested=${1:-$(uname -s | tr '[:upper:]' '[:lower:]')}
case "$requested" in
  cpu) profile=cpu ;;
  macos) profile=macos ;;
  linux) profile=linux ;;
  windows) profile=windows ;;
  *) echo "unsupported platform: $requested" >&2; exit 2 ;;
esac
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cyna=${CYNA_BIN:-cyna}

"$root/tools/configure-provider.sh" "$profile"

case "$profile" in
  cpu|windows)
    entry=src/main_cpu.cy
    ;;
  macos)
    entry=src/main.cy
    ;;
  linux)
    entry=src/main_linux.cy
    ;;
  *) echo "unsupported build platform: $profile" >&2; exit 2 ;;
esac

exec "$cyna" build "$root/$entry" --output "$root/build/affon-$profile"
