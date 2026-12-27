#!/bin/sh
# Rebuilds the locked requirements for Windows (needs "uv").
set -e
cd "$(dirname "$0")/.."
options="--quiet --generate-hashes --python-version 3.11 --python-platform x86_64-pc-windows-msvc
         --no-annotate --custom-compile-command scripts/lock.sh"
uv pip compile $options packaging/requirements.in -o requirements.txt
uv pip compile $options packaging/requirements-dev.in -o requirements-dev.txt
