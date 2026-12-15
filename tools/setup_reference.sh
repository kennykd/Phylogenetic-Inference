#!/usr/bin/env bash
# Clones github.com/ekmolloy/njmerge at a pinned commit into .ref_njmerge/
# (repo-local, gitignored) and applies reference_patches.diff cleanly.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REF_URL="https://github.com/ekmolloy/njmerge.git"
PINNED_COMMIT="b8343ac0a0f46f3a1a993ee6acb3f7706dc3c61d"
REF_DIR="${REPO_ROOT}/.ref_njmerge"
PATCH_FILE="${REPO_ROOT}/tools/reference_patches.diff"

if [[ ! -f "${PATCH_FILE}" ]]; then
    echo "ERROR: Patch file not found: ${PATCH_FILE}" >&2
    exit 1
fi

if [[ -d "${REF_DIR}/.git" ]]; then
    echo "[setup_reference] Resetting existing ${REF_DIR} to pinned commit ${PINNED_COMMIT}..."
    git -C "${REF_DIR}" reset --hard "${PINNED_COMMIT}"
    git -C "${REF_DIR}" clean -fd
else
    rm -rf "${REF_DIR}"
    echo "[setup_reference] Cloning ${REF_URL} into ${REF_DIR}..."
    git clone "${REF_URL}" "${REF_DIR}"
    git -C "${REF_DIR}" checkout --detach "${PINNED_COMMIT}"
fi

ACTUAL_COMMIT="$(git -C "${REF_DIR}" rev-parse HEAD)"
if [[ "${ACTUAL_COMMIT}" != "${PINNED_COMMIT}" ]]; then
    echo "ERROR: Expected commit ${PINNED_COMMIT}, got ${ACTUAL_COMMIT}" >&2
    exit 1
fi

echo "[setup_reference] Applying ${PATCH_FILE}..."
git -C "${REF_DIR}" apply --check "${PATCH_FILE}"
git -C "${REF_DIR}" apply "${PATCH_FILE}"
echo "[setup_reference] Ready: ${REF_DIR}/python/njmerge.py (pinned at ${PINNED_COMMIT})"
