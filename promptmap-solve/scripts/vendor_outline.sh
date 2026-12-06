#!/bin/sh
# Rebuild vendor/hstream_outline-*.whl from the local hstream checkout, then relock.
set -e
here=$(cd "$(dirname "$0")/.." && pwd)
rm -f "$here"/vendor/hstream_outline-*.whl
(cd "$here/../../hstream/hstream-outline" && uv build --wheel -q -o "$here/vendor")
rm -f "$here/vendor/.gitignore"  # uv build writes one that would hide the wheel from git
cd "$here" && uv lock -q --upgrade-package hstream-outline && uv sync -q
ls "$here/vendor"
