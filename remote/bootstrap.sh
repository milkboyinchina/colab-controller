#!/bin/sh
# Runs ON the Colab VM. Driven by colabctl; reads /content/remote.env.
#
# Shell is the right tool here: apt, git, PATH shims, process control. Anything
# touching JSON is delegated to patch_config.py.
set -eu

log() { echo "[bootstrap] $*"; }

[ -f /content/remote.env ] || { log "missing /content/remote.env"; exit 1; }

# `set -a` so every POLY_* and HF_TOKEN reaches child processes (patch_config.py,
# setup.sh, curl). Without it nothing below is visible to them.
set -a
# shellcheck disable=SC1091
. /content/remote.env
set +a

: "${POLY_FAMILY:?}" "${POLY_MODEL:?}" "${COLAB_PROJECT:?}" "${POLY_DATA:?}" "${POLY_PORT:?}"
POLY_REF="${POLY_REF:-latest-release}"
export POLY_DATA                     # setup.sh must write where colabctl looks
export PATH="/content/pybin:$PATH"

log "family=$POLY_FAMILY model=$POLY_MODEL ctx=$POLY_CONTEXT kv=$POLY_KV port=$POLY_PORT ref=$POLY_REF"

# ── 1. an interpreter that can actually build a venv ───────────────────────
# Colab's default python3 is 3.13 without ensurepip, so setup.sh's own check
# fails and its apt fallback installs venv for 3.12 without changing $PY.
py_ok() { "$1" -c 'import sys, venv, ensurepip; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; }

POLY_PY=""
for candidate in python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$candidate" >/dev/null 2>&1 && py_ok "$candidate"; then
    POLY_PY="$candidate"
    break
  fi
done
if [ -z "$POLY_PY" ]; then
  log "no python with venv+ensurepip; trying apt"
  apt-get update -qq >/dev/null 2>&1 || true
  apt-get install -y -qq python3 python3-venv python3-pip >/dev/null 2>&1 || true
  for candidate in python3.12 python3.11 python3.10 python3; do
    if command -v "$candidate" >/dev/null 2>&1 && py_ok "$candidate"; then
      POLY_PY="$candidate"
      break
    fi
  done
fi
[ -n "$POLY_PY" ] || { log "FATAL: no python with venv+ensurepip"; exit 1; }
POLY_PY_PATH="$(command -v "$POLY_PY")"
log "python: $POLY_PY ($POLY_PY_PATH)"

mkdir -p /content/pybin
# Use an exec wrapper rather than a symlink: a symlink outside the target's
# prefix can make Python resolve sys.prefix from /content/pybin and lose
# ensurepip. The wrapper also avoids a stale cached `python3` (Colab's 3.13
# without ensurepip) surviving the PATH shim change.
rm -f /content/pybin/python3
printf '#!/bin/sh\nexec "%s" "$@"\n' "$POLY_PY_PATH" > /content/pybin/python3
chmod 0755 /content/pybin/python3
hash -r 2>/dev/null || true
/content/pybin/python3 -c 'import venv, ensurepip' || {
  log "FATAL: shim does not satisfy setup.sh (python3 -> $POLY_PY_PATH)"
  exit 1
}
[ "$(command -v python3)" = "/content/pybin/python3" ] || {
  log "FATAL: python3 does not resolve to /content/pybin/python3 ($(command -v python3 || true))"
  exit 1
}

# ── 2. the engine source ───────────────────────────────────────────────────
# Pin to the latest stable PolyStrata release so setup.sh downloads the
# matching ready-made strata-poly asset instead of compiling from source.
# PolyStrata assets are keyed by the engine source hash; an unpinned `main`
# checkout is often ahead of the release and falls back to a 10-30 minute build.
resolve_poly_ref() {
  case "${POLY_REF:-latest-release}" in
    latest-release)
      base="${POLY_REPO%.git}"
      base="${base%/}"
      case "$base" in
        https://github.com/*) ;;
        *) return 1 ;;
      esac
      url="$(curl -fsSLI -o /dev/null -w '%{url_effective}' \
        "$base/releases/latest" 2>/dev/null || true)"
      case "$url" in
        */releases/tag/*) ;;
        *) return 1 ;;
      esac
      tag="${url##*/}"
      [ -n "$tag" ] || return 1
      printf '%s\n' "$tag"
      return 0
      ;;
    *)
      printf '%s\n' "$POLY_REF"
      return 0
      ;;
  esac
}

if [ ! -d "$COLAB_PROJECT/.git" ]; then
  case "$COLAB_PROJECT" in
    / | /content | "") log "FATAL: refusing to delete COLAB_PROJECT=$COLAB_PROJECT"; exit 1 ;;
  esac
  if [ "${#COLAB_PROJECT}" -lt 10 ]; then
    log "FATAL: COLAB_PROJECT=$COLAB_PROJECT is too short to delete safely"; exit 1
  fi
  log "cloning engine source"
  rm -rf -- "$COLAB_PROJECT"
  if USE_REF="$(resolve_poly_ref)"; then
    if [ "$POLY_REF" = "latest-release" ]; then
      log "resolved latest PolyStrata release: $USE_REF"
    else
      log "checkout ref: $USE_REF"
    fi
    git clone --depth 1 -q --branch "$USE_REF" "$POLY_REPO" "$COLAB_PROJECT" || {
      log "FATAL: git clone failed for $POLY_REPO (ref $USE_REF)"
      exit 1
    }
  else
    log "WARNING: could not resolve latest PolyStrata release; cloning default branch (the engine may compile locally)"
    git clone --depth 1 -q "$POLY_REPO" "$COLAB_PROJECT"
  fi
  log "engine source commit: $(git -C "$COLAB_PROJECT" rev-parse --short HEAD 2>/dev/null || echo unknown)"
fi
cd "$COLAB_PROJECT"

MODEL_DIR="$POLY_DATA/models/${POLY_FAMILY}-${POLY_MODEL}"
MARKER="$POLY_DATA/.tier-${POLY_FAMILY}-${POLY_MODEL}.ok"

# A tier is installed when setup.sh finished for it. The marker is written after
# a successful run, so this works for 1, 2 or 3 shards -- a fixed
# *-00002-of-00002.gguf test would never match a single-file model.
have_tier() {
  [ -f "$1" ] && ls "$2"/*.gguf >/dev/null 2>&1
}

install_tier() {
  _family="$1"; _model="$2"
  log "installing $_family / $_model"
  ./setup.sh --family "$_family" --model "$_model" \
             --mtp "${POLY_MTP:-on}" --drafter "${POLY_DRAFTER:-mtp}" \
             --yes --no-start
}

# ── 3. the chosen tier ─────────────────────────────────────────────────────
if have_tier "$MARKER" "$MODEL_DIR"; then
  log "tier already installed"
else
  log "downloading several GB; this is the long part"
  install_tier "$POLY_FAMILY" "$POLY_MODEL" || { log "FATAL: setup.sh failed"; exit 1; }
  : > "$MARKER"
fi

# setup.sh may ignore POLY_DATA. If it wrote somewhere else, say so loudly
# instead of failing later with a mystifying "no shard 1 to replace".
if [ ! -d "$MODEL_DIR" ]; then
  log "FATAL: setup.sh did not write to $MODEL_DIR (POLY_DATA may be ignored)"
  log "  gguf files actually found:"
  find /content -maxdepth 6 -name '*.gguf' -printf '%s\t%p\n' 2>/dev/null | head -5 | \
    while IFS= read -r line; do log "    $line"; done
  exit 1
fi

# ── 4. optional extra tiers for in-session hot-swap ────────────────────────
if [ -n "${POLY_PREFETCH:-}" ]; then
  _ifs="$IFS"
  IFS=,
  set -f
  for extra in $POLY_PREFETCH; do
    [ -n "$extra" ] || continue
    _dir="$POLY_DATA/models/${POLY_FAMILY}-${extra}"
    _mark="$POLY_DATA/.tier-${POLY_FAMILY}-${extra}.ok"
    if have_tier "$_mark" "$_dir"; then
      log "prefetch $extra: already present"
    else
      install_tier "$POLY_FAMILY" "$extra" || log "prefetch $extra failed (continuing)"
    fi
  done
  set +f
  IFS="$_ifs"
fi

# ── 5. optional custom/abliterated trunk overlay ───────────────────────────
if [ -n "${OVERRIDE_HF_REPO:-}" ]; then
  log "override trunk from $OVERRIDE_HF_REPO"

  OVERRIDE_URL="$(python3 /content/patch_config.py resolve \
      --repo "$OVERRIDE_HF_REPO" --variant "${OVERRIDE_VARIANT:-}" 2>/dev/null)" || {
    log "FATAL: could not resolve a shard in $OVERRIDE_HF_REPO"; exit 1; }

  EXPECTED="${OVERRIDE_SHA256:-}"
  if [ -z "$EXPECTED" ]; then
    EXPECTED="$(python3 /content/patch_config.py sha \
        --repo "$OVERRIDE_HF_REPO" --url "$OVERRIDE_URL" 2>/dev/null || true)"
  fi
  EXPECTED="$(printf '%s' "$EXPECTED" | tr 'A-F' 'a-f')"

  if [ -z "$EXPECTED" ] && [ "${OVERRIDE_ALLOW_UNVERIFIED:-false}" != "true" ]; then
    log "FATAL: no checksum could be resolved for the override."
    log "  Set OVERRIDE_SHA256, or OVERRIDE_ALLOW_UNVERIFIED=true to accept the risk."
    exit 1
  fi

  # The tier's shard 1, whatever its name: first *-00001-of-*.gguf, else the only .gguf.
  TARGET="$(ls "$MODEL_DIR"/*-00001-of-*.gguf 2>/dev/null | head -1 || true)"
  if [ -z "$TARGET" ]; then
    TARGET="$(ls "$MODEL_DIR"/*.gguf 2>/dev/null | head -1 || true)"
  fi
  [ -n "$TARGET" ] || { log "FATAL: no .gguf to replace in $MODEL_DIR"; exit 1; }

  # Already the right file? Nothing to do.
  if [ -n "$EXPECTED" ] && [ -f "$TARGET" ] &&
     [ "$(sha256sum "$TARGET" | cut -d' ' -f1)" = "$EXPECTED" ]; then
    log "override already in place"
  else
    if [ "${KEEP_ORIGINAL:-true}" = "true" ] && [ ! -f "$TARGET.official" ]; then
      cp -p "$TARGET" "$TARGET.official"
      log "kept original as $(basename "$TARGET").official"
    fi

    NEW="$TARGET.new.$$"
    log "downloading override"
    if [ -n "${HF_TOKEN:-}" ]; then
      CFG="$(mktemp)"
      chmod 600 "$CFG"
      printf 'header = "Authorization: Bearer %s"\n' "$HF_TOKEN" > "$CFG"
      curl -fL --retry 3 -C - -K "$CFG" -o "$NEW" "$OVERRIDE_URL"
      rm -f "$CFG"
    else
      curl -fL --retry 3 -C - -o "$NEW" "$OVERRIDE_URL"
    fi

    # Verify BEFORE replacing: a failed download must never become the model.
    if [ -n "$EXPECTED" ]; then
      ACTUAL="$(sha256sum "$NEW" | cut -d' ' -f1)"
      if [ "$ACTUAL" != "$EXPECTED" ]; then
        rm -f "$NEW"
        log "FATAL: checksum mismatch"
        log "  expected $EXPECTED"
        log "  actual   $ACTUAL"
        exit 1
      fi
      log "checksum ok"
    else
      log "WARNING: OVERRIDE_ALLOW_UNVERIFIED=true; using an unverified file"
    fi

    mv -f "$NEW" "$TARGET"
    log "override installed"
  fi
fi

# ── 5b. report whether setup used the ready-made engine ────────────────────
if [ -f "$COLAB_PROJECT/terminal/engine-poly/BUILD.json" ]; then
  log "engine build: $(/content/pybin/python3 -c '
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except Exception:
    print("metadata-unreadable"); raise SystemExit
print("source=%s archs=%s cuda=%s" % (
    d.get("source", "?"),
    ",".join(str(x) for x in d.get("archs", [])) or "?",
    d.get("cuda", "?")))
' "$COLAB_PROJECT/terminal/engine-poly/BUILD.json" 2>/dev/null || echo metadata-unreadable)"
fi

# ── 6. patch port / context / kv, and prove it applied ─────────────────────
RUN_SCRIPT="$(python3 /content/patch_config.py patch \
    --proj "$COLAB_PROJECT" \
    --family "$POLY_FAMILY" \
    --model "$POLY_MODEL" \
    --port "$POLY_PORT" \
    --context "$POLY_CONTEXT" \
    --kv "$POLY_KV" \
    --extra "${POLY_ARGS:-}")" || { log "FATAL: config patch failed"; exit 1; }
log "run script: $RUN_SCRIPT"

# ── 7. start the engine ────────────────────────────────────────────────────
cd "$COLAB_PROJECT/terminal"
setsid nohup "$RUN_SCRIPT" < /dev/null > /content/server.log 2>&1 &
log "engine started (pid $!)"

log "bootstrap done; colabctl is polling /health"
