#!/bin/sh
set -eu

profile=${1:-cpu}
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)

"$root/scripts/configure-provider.sh" "$profile"

case "$profile" in
  cpu)
    binary="$root/build/affon-cpu"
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
esac

if [ ! -x "$binary" ]; then
  echo "missing $binary; run scripts/build-provider.sh $profile first" >&2
  exit 2
fi

shift
if [ "$#" -eq 0 ]; then
  set -- test/e2e/program/operations test/e2e/program/execution test/e2e/program/training
fi

cd "$root"
AFFON_ROOT="$root" RUNTIME_PACKAGE_PATH="$root/packages" AFFON_TEST_DEVICES="$device" \
  exec "$binary" test "$@"
