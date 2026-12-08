#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 ]]; then
    printf 'Usage: %s /path/to/Lite3_rl_deploy\n' "$0" >&2
    exit 2
fi

package_dir=$(cd -- "$(dirname -- "$0")" && pwd -P)
repo=$(cd -- "$1" && pwd -P)
expected=c2432945161d38fec8633a997ce5f9f0dc8c5ec2
if [[ "$(git -C "$repo" rev-parse --show-toplevel)" != "$repo" ||
      "$(git -C "$repo" rev-parse HEAD)" != "$expected" ]]; then
    printf 'Expected the root of an official Lite3_rl_deploy checkout at %s.\n' "$expected" >&2
    exit 1
fi

patch="$package_dir/lite3_long_straight_800.patch"
model="$package_dir/lite3_long_straight_800.onnx"
destination="$repo/policy/ppo/lite3_long_straight_800.onnx"
patch_applied=false
if git -C "$repo" apply --reverse --check "$patch" 2>/dev/null; then
    patch_applied=true
    if cmp -s "$model" "$destination"; then
        printf 'Lite3 Long Straight model_800 is already installed in %s.\n' "$repo"
        exit 0
    fi
fi
if [[ -e "$destination" || -L "$destination" ]]; then
    printf 'A model already exists at %s. Use a fresh upstream checkout.\n' "$destination" >&2
    exit 1
fi
if ! "$patch_applied"; then
    git -C "$repo" apply --check "$patch"
fi

staged=$(mktemp "$repo/policy/ppo/.lite3-long-straight.XXXXXXXX")
trap 'rm -f -- "$staged"' EXIT
cp -- "$model" "$staged"
chmod 644 "$staged"
if ! "$patch_applied"; then
    git -C "$repo" apply "$patch"
fi
if ! ln -- "$staged" "$destination"; then
    if ! "$patch_applied"; then
        git -C "$repo" apply --reverse "$patch"
    fi
    exit 1
fi
printf 'Installed Lite3 Long Straight model_800 in %s.\n' "$repo"
