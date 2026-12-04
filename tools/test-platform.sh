#!/bin/sh
set -eu

host=$(uname -s)
case "$host" in
  Darwin) default_profile=macos ;;
  Linux) default_profile=linux ;;
  MINGW*|MSYS*|CYGWIN*) default_profile=windows ;;
  *)
    echo "unsupported host: $host" >&2
    exit 2
    ;;
esac

requested=${1:-$default_profile}
case "$requested" in
  cpu) profile=cpu ;;
  macos) profile=macos ;;
  linux) profile=linux ;;
  windows) profile=windows ;;
  *) echo "unsupported platform: $requested" >&2; exit 2 ;;
esac
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)

case "$profile" in
  cpu) ;;
  macos)
    [ "$host" = Darwin ] || {
      echo "macos tests must run on macOS; found $host" >&2
      exit 2
    }
    ;;
  linux)
    [ "$host" = Linux ] || {
      echo "linux tests must run on Linux; found $host" >&2
      exit 2
    }
    ;;
  windows)
    case "$host" in
      MINGW*|MSYS*|CYGWIN*) ;;
      *)
        echo "windows tests must run on Windows; found $host" >&2
        exit 2
        ;;
    esac
    ;;
esac

"$root/tools/configure-platform.sh" "$profile"

case "$profile" in
  cpu)
    binary="$root/build/affon-cpu"
    devices=cpu
    ;;
  windows)
    binary="$root/build/affon-windows"
    devices=cpu,cuda
    ;;
  macos)
    binary="$root/build/affon-macos"
    devices=cpu,metal
    ;;
  linux)
    binary="$root/build/affon-linux"
    devices=cpu,cuda
    ;;
  *) echo "unsupported test platform: $profile" >&2; exit 2 ;;
esac

if [ ! -x "$binary" ]; then
  echo "missing $binary; run tools/build-platform.sh $profile first" >&2
  exit 2
fi

if [ "$#" -gt 0 ]; then shift; fi
if [ "$#" -eq 0 ]; then
  set -- test/e2e/program/operations test/e2e/program/execution test/e2e/program/training
fi

cd "$root"
AFFON_ROOT="$root" RUNTIME_PACKAGE_PATH="$root/packages" AFFON_TEST_DEVICES="$devices" \
  exec "$binary" test "$@"
