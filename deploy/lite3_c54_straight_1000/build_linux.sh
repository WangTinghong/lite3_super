#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 ]]; then
    printf 'Usage: %s /path/to/Lite3_rl_deploy {sim|arm}\n' "$0" >&2
    exit 2
fi
repo=$(cd -- "$1" && pwd -P)
case "$2" in
    sim) platform=x86; simulation=ON; build=build-c54-sim ;;
    arm) platform=arm; simulation=OFF; build=build-c54-arm ;;
    *) printf 'Expected sim or arm\n' >&2; exit 2 ;;
esac
test -r "$repo/policy/ppo/lite3_c54_straight_1000.onnx"
cmake -S "$repo" -B "$repo/$build" -DBUILD_PLATFORM="$platform" -DBUILD_SIM="$simulation" -DSEND_REMOTE=OFF
cmake --build "$repo/$build" -j2
if [[ "$platform" == x86 && "$(uname -m)" == x86_64 || "$platform" == arm && "$(uname -m)" == aarch64 ]]; then
    (cd "$repo/$build" && ./rl_deploy --check-policy)
else
    printf 'Move the built checkout to the target architecture and run ./rl_deploy --check-policy there.\n'
fi
