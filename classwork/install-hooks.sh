#!/bin/sh
# Symlink classwork/hooks/pre-commit into this repository's git hooks directory.
set -e
top=$(git rev-parse --show-toplevel)
hooks=$(git rev-parse --git-path hooks)
mkdir -p "$hooks"
ln -sf "$top/classwork/hooks/pre-commit" "$hooks/pre-commit"
chmod +x "$top/classwork/hooks/pre-commit"
echo "installed $hooks/pre-commit"
