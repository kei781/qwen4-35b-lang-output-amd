#!/usr/bin/env bash
# Serve the patched build in its own container (default qwen4-langtest on 127.0.0.1:8002, one session).
#
#   WORK=~/gufo-langtest MODEL=/models/Qwen4-...-I4R128.gguf DRAFT=/models/Qwen4-...-DFlash2-Q4_K_M.gguf \
#   GUFO_LANG_POLICY=ko ./gufo/scripts/run-langtest.sh
#
# GUFO_LANG_POLICY  server default profile (ko, en, ja, ...); empty or "off" keeps the policy off unless a
#                   request sets "lang_policy". Requests may always send "lang_policy": "off" | "<profile>".
# SPEC              dflash2 (default) or off (autoregressive, for losslessness checks)
# DF_BASE / DF_ROW  DFlash2 verify width scaling (0.85 / 0.45 for Q8_0-I4R128 targets)
# NAME / PORT / LEN container name (qwen4-langtest), port (8002), context (32768)
set -euo pipefail
WORK="$(realpath "${WORK:?set WORK to the directory build.sh created}")"
MODEL="$(realpath "${MODEL:?set MODEL to the target GGUF}")"
DRAFT="$(realpath "${DRAFT:?set DRAFT to the DFlash2 drafter GGUF}")"
NAME="${NAME:-qwen4-langtest}"
PORT="${PORT:-8002}"
SPEC="${SPEC:-dflash2}"
LEN="${LEN:-32768}"
NIX_IMAGE="nixos/nix@sha256:746280551ddc1c72177d1a597c05eacac86dfaa18d5d649bf86411278bcd5470"
BUILD=build/strix-halo
args=(--model "/models/model/$(basename "${MODEL}")")
mounts=(-v "$(dirname "${MODEL}"):/models/model:ro")
case "${SPEC}" in
  dflash2) mounts+=(-v "$(dirname "${DRAFT}"):/models/draft:ro")
           args+=(--speculative dflash2 --dflash-model "/models/draft/$(basename "${DRAFT}")") ;;
  off) args+=(--speculative off) ;;
  *) echo "SPEC: dflash2 or off" >&2; exit 1 ;;
esac
docker rm -f "${NAME}" >/dev/null 2>&1 || true
kfd_gid="$(stat -c %g /dev/kfd)"
groups=(--group-add "${kfd_gid}")
if [[ -e /dev/dri/renderD128 ]]; then
  dri_gid="$(stat -c %g /dev/dri/renderD128)"
  [[ "${dri_gid}" == "${kfd_gid}" ]] || groups+=(--group-add "${dri_gid}")
fi
exec docker run -d --name "${NAME}" --network host \
  --device /dev/kfd --device /dev/dri "${groups[@]}" \
  --ipc=host --ulimit memlock=-1:-1 \
  -v gufo-nix-store:/nix:ro -v "${WORK}/gufo:/work:ro" "${mounts[@]}" \
  -e GUFO_DFLASH2_BASE_SCALE="${DF_BASE:-0.85}" -e GUFO_DFLASH2_ROW_SCALE="${DF_ROW:-0.45}" \
  -e GUFO_LANG_POLICY="${GUFO_LANG_POLICY:-}" \
  "${NIX_IMAGE}" \
  sh -euc ". /work/${BUILD}/rocr_env.sh; export LD_LIBRARY_PATH=\"\${GUFO_ROCR_LIB}\"; exec /work/${BUILD}/gufo \"\$@\"" -- \
  serve llm "${args[@]}" --host 127.0.0.1 --port "${PORT}" --sessions 1 --context "${LEN}" "$@"
