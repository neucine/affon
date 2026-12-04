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
cyna=${CYNA_BIN:-cyna}

case "$profile" in
  cpu) ;;
  macos)
    [ "$host" = Darwin ] || {
      echo "macos builds must run on macOS; found $host" >&2
      exit 2
    }
    ;;
  linux)
    [ "$host" = Linux ] || {
      echo "linux builds must run on Linux; found $host" >&2
      exit 2
    }
    ;;
  windows)
    case "$host" in
      MINGW*|MSYS*|CYGWIN*) ;;
      *)
        echo "windows builds must run on Windows; found $host" >&2
        exit 2
        ;;
    esac
    ;;
esac

"$root/tools/configure-platform.sh" "$profile"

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
  windows)
    entry=src/main_windows.cy
    ;;
  *) echo "unsupported build platform: $profile" >&2; exit 2 ;;
esac

exec "$cyna" build "$root/$entry" --output "$root/build/affon-$profile"
