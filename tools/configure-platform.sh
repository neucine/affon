#!/bin/sh
set -eu

profile=${1:-}
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)

case "$profile" in
  cpu)
    manifest=cyna.portable.toml
    ;;
  windows|windows-x64)
    manifest=cyna.windows.toml
    ;;
  macos|darwin|darwin-arm64)
    manifest=cyna.macos.toml
    ;;
  linux|linux-x64)
    manifest=cyna.linux.toml
    ;;
  *)
    echo "usage: $0 {macos|linux|windows|cpu}; cpu is for isolation tests only" >&2
    exit 2
    ;;
esac

ln -sfn "$manifest" "$root/cyna.toml"
printf '%s\n' "$manifest"
