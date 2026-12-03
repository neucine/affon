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

"$root/tools/configure-provider.sh" "$profile"

case "$profile" in
  cpu)
    binary="$root/build/affon-cpu"
    device=cpu
    ;;
  windows)
    binary="$root/build/affon-windows"
    device=cpu
    ;;
  macos)
    binary="$root/build/affon-macos"
    device=metal
    ;;
  linux)
    binary="$root/build/affon-linux"
    device=cuda
    ;;
  *) echo "unsupported test platform: $profile" >&2; exit 2 ;;
esac

if [ ! -x "$binary" ]; then
  echo "missing $binary; run tools/build-provider.sh $profile first" >&2
  exit 2
fi

if [ "$#" -gt 0 ]; then shift; fi
if [ "$#" -eq 0 ]; then
  set -- test/e2e/program/operations test/e2e/program/execution test/e2e/program/training
fi

cd "$root"
AFFON_ROOT="$root" RUNTIME_PACKAGE_PATH="$root/packages" AFFON_TEST_DEVICES="$device" \
  exec "$binary" test "$@"
