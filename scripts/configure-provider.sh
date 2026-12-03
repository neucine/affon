#!/bin/sh
set -eu

profile=${1:-}
root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)

case "$profile" in
  cpu)
    manifest=cyna.cpu.toml
    ;;
  macos)
    manifest=cyna.macos.toml
    ;;
  linux)
    manifest=cyna.linux.toml
    ;;
  *)
    echo "usage: $0 {cpu|macos|linux}" >&2
    exit 2
    ;;
esac

ln -sfn "$manifest" "$root/cyna.toml"
printf '%s\n' "$manifest"
