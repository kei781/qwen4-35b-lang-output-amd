#!/usr/bin/env bash
# Apply patches/gufo-lang-policy.diff to a COPY of a qwen4-35b-strix-halo checkout and build it.
# The original checkout (and any server running from it) is left untouched.
#
#   STRIX=~/qwen4-35b-strix-halo WORK=~/gufo-langtest ./gufo/scripts/build.sh
#
# STRIX  a qwen4-35b-strix-halo checkout whose ./build.sh has already built gufo (gufo/ at c4724bfc + strix-halo patches)
# WORK   a new directory for the patched copy (the copy keeps the build tree, so the rebuild is incremental)
# JOBS   parallel compile jobs (default 16)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STRIX="$(realpath "${STRIX:?set STRIX to the qwen4-35b-strix-halo checkout}")"
WORK="$(realpath -m "${WORK:?set WORK to a new directory}")"
PATCH="${HERE}/../patches/gufo-lang-policy.diff"
[[ -x "${STRIX}/build.sh" && -d "${STRIX}/gufo/.git" ]] || { echo "${STRIX} is not a built qwen4-35b-strix-halo checkout" >&2; exit 1; }
[[ ! -e "${WORK}/gufo" ]] || { echo "${WORK}/gufo already exists" >&2; exit 1; }
mkdir -p "${WORK}"
cp -a "${STRIX}/patches" "${WORK}/"
cp -a "${STRIX}/gufo" "${WORK}/gufo"
git -C "${WORK}/gufo" apply "${PATCH}"
# Same build, separate container name so it never collides with a build of the original checkout.
sed -e 's/--name gufo-strix-halo-build/--name gufo-langtest-build/' "${STRIX}/build.sh" > "${WORK}/build.sh"
chmod +x "${WORK}/build.sh"
cd "${WORK}" && JOBS="${JOBS:-16}" ./build.sh
