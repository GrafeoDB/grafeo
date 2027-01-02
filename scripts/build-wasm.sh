#!/usr/bin/env bash
# Build a WASM package with the `wasm` profile (speed at a small size).
#
# Usage:
#   ./scripts/build-wasm.sh                           # default: GQL only, web target
#   ./scripts/build-wasm.sh --features ai              # GQL + AI search
#   ./scripts/build-wasm.sh --features full            # all languages + AI
#   ./scripts/build-wasm.sh --out-dir path/to/output   # custom output directory
#   ./scripts/build-wasm.sh --features rdf --no-size-gate  # report the size, apply no limit
#   ./scripts/build-wasm.sh --target bundler --scope grafeo-db
#
# Requirements: rustup target wasm32-unknown-unknown, wasm-bindgen-cli, and
# wasm-opt (Binaryen): fetched and checksum-verified automatically on x86_64
# Linux, otherwise required on PATH at the version in scripts/binaryen.version.

set -euo pipefail

CRATE_DIR="crates/bindings/wasm"
OUT_DIR=""
PROFILE="wasm"
TARGET="web"
SCOPE=""
FEATURES=""
SIZE_GATE="yes"
PKG_NAME="@grafeo-db/wasm"

while [[ $# -gt 0 ]]; do
    case $1 in
        --target)   TARGET="$2"; shift 2 ;;
        --scope)    SCOPE="--scope $2"; shift 2 ;;
        --features) FEATURES="--features $2"; shift 2 ;;
        --out-dir)  OUT_DIR="$2"; shift 2 ;;
        --name)     PKG_NAME="$2"; shift 2 ;;
        --release)  PROFILE="release"; shift ;;
        --no-size-gate) SIZE_GATE="no"; shift ;;
        *)          echo "Unknown option: $1"; exit 1 ;;
    esac
done

# Default output directory
if [[ -z "$OUT_DIR" ]]; then
    OUT_DIR="${CRATE_DIR}/pkg"
fi

echo "Building WASM (profile: ${PROFILE}, target: ${TARGET})"

# wasm-opt (Binaryen) preflight. Resolve a pinned wasm-opt BEFORE the long
# cargo build, so a host without it fails fast instead of compiling everything
# and leaving an unoptimized package behind. On x86_64 Linux (CI and release)
# the pinned archive is downloaded and checksum-verified; the kept archive is
# re-verified against the pin on every run and the static binary re-extracted,
# so a truncated or swapped wasm-opt is never reused. Elsewhere a wasm-opt of
# the pinned major version must be on PATH.
# shellcheck source=scripts/binaryen.version
source "$(dirname "${BASH_SOURCE[0]}")/binaryen.version"
BINARYEN_MAJOR="${BINARYEN_VERSION#version_}"
BINARYEN_MAJOR="${BINARYEN_MAJOR%%.*}"

ensure_wasm_opt() {
    local cache dir archive url
    cache="${CARGO_TARGET_DIR:-target}/binaryen"
    dir="${cache}/binaryen-${BINARYEN_VERSION}"
    if [[ "$(uname -s)" == "Linux" && "$(uname -m)" == "x86_64" ]]; then
        archive="${cache}/binaryen-${BINARYEN_VERSION}-x86_64-linux.tar.gz"
        url="https://github.com/WebAssembly/binaryen/releases/download/${BINARYEN_VERSION}/binaryen-${BINARYEN_VERSION}-x86_64-linux.tar.gz"
        mkdir -p "$cache"
        # Re-verify the kept archive every run; download only when it is missing
        # or fails the pin. The binary is re-extracted below, so a corrupt or
        # swapped bin/wasm-opt left by an interrupted run is never trusted.
        if ! echo "${BINARYEN_SHA256_LINUX_X64}  ${archive}" | sha256sum -c --status - 2>/dev/null; then
            echo "  fetching pinned wasm-opt (${BINARYEN_VERSION})..."
            curl -fsSL --retry 3 --retry-all-errors --connect-timeout 30 "$url" -o "$archive"
            echo "${BINARYEN_SHA256_LINUX_X64}  ${archive}" | sha256sum -c - \
                || { echo "Error: wasm-opt archive checksum mismatch for ${archive##*/}" >&2; exit 1; }
        fi
        # Extract only the static binary; the full tree is ~450 MB and CI caches target/.
        tar -xzf "$archive" -C "$cache" "binaryen-${BINARYEN_VERSION}/bin/wasm-opt"
        WASM_OPT="${dir}/bin/wasm-opt"
        [[ -x "$WASM_OPT" ]] \
            || { echo "Error: wasm-opt not found in ${archive##*/} (expected bin/wasm-opt)" >&2; exit 1; }
    else
        if ! command -v wasm-opt >/dev/null 2>&1; then
            echo "Error: wasm-opt (Binaryen ${BINARYEN_VERSION}) is required but not on PATH." >&2
            echo "       Install it from https://github.com/WebAssembly/binaryen/releases" >&2
            exit 1
        fi
        WASM_OPT="wasm-opt"
        if ! "$WASM_OPT" --version 2>/dev/null | grep -qw "version ${BINARYEN_MAJOR}"; then
            echo "Error: wasm-opt on PATH is not Binaryen ${BINARYEN_VERSION} (need 'version ${BINARYEN_MAJOR}')." >&2
            echo "       Found: $("$WASM_OPT" --version 2>&1 | head -n1)" >&2
            exit 1
        fi
    fi
}

ensure_wasm_opt

# Step 1: Cargo build
CARGO_CMD="cargo build --target wasm32-unknown-unknown --profile ${PROFILE} -p grafeo-wasm"
if [[ -n "$FEATURES" ]]; then
    CARGO_CMD="${CARGO_CMD} ${FEATURES}"
fi
echo "  cargo build..."
# Filter cargo's chatter to compile/warn/error lines while preserving its exit
# status via PIPESTATUS. errexit + pipefail are disabled briefly so neither
# grep's "no-match" exit (1) nor a cargo failure short-circuits before we read
# PIPESTATUS[0]. Cannot use `|| true` here because that runs `true` as its own
# command and clobbers PIPESTATUS to [0].
set +e +o pipefail
eval "$CARGO_CMD" 2>&1 \
    | grep -E "^error|^   --> |Compiling grafeo-wasm|Finished|warning:"
CARGO_STATUS=${PIPESTATUS[0]}
set -e -o pipefail
if [[ "$CARGO_STATUS" -ne 0 ]]; then
    echo "Error: cargo build failed (exit ${CARGO_STATUS}). Re-run without the filter to see full output:"
    echo "  ${CARGO_CMD}"
    exit "$CARGO_STATUS"
fi

# Determine the output path (profile name maps to directory)
# Cargo writes into CARGO_TARGET_DIR when set: read the build from there,
# not from an older one left in target/.
WASM_FILE="${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/${PROFILE}/grafeo_wasm.wasm"

if [[ ! -f "$WASM_FILE" ]]; then
    echo "Error: ${WASM_FILE} not found"
    exit 1
fi

# Step 2: wasm-bindgen
echo "  wasm-bindgen..."
rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"
wasm-bindgen --target "$TARGET" --out-dir "$OUT_DIR" "$WASM_FILE"

# Step 2b: wasm-bindgen does not emit a package.json. Write a minimal one
# so the output is installable via npm `file:` links and symlinked node_modules.
# Version mirrors [workspace.package] in Cargo.toml.
PKG_VERSION=$(awk '/^\[workspace\.package\]/{p=1;next} /^\[/{p=0} p && /^version[[:space:]]*=/{gsub(/[" ]/,"",$3); print $3; exit}' Cargo.toml)
PKG_VERSION="${PKG_VERSION:-0.0.0}"

# wasm-bindgen emits different module formats per target:
#   nodejs     -> CommonJS
#   no-modules -> plain script that defines a global (no module system)
#   web/bundler/deno -> ESM
# The package.json "type" field must match the module format of the generated .js shim.
case "$TARGET" in
    nodejs|no-modules)
        PKG_TYPE="commonjs"
        PKG_MODULE_FIELD=""
        ;;
    web|bundler|deno)
        PKG_TYPE="module"
        PKG_MODULE_FIELD='  "module": "grafeo_wasm.js",'$'\n'
        ;;
    *)
        echo "Error: unsupported wasm-bindgen target: $TARGET" >&2
        echo "       expected one of: web, bundler, nodejs, no-modules, deno" >&2
        exit 1
        ;;
esac

cat > "$OUT_DIR/package.json" <<EOF
{
  "name": "$PKG_NAME",
  "version": "$PKG_VERSION",
  "type": "$PKG_TYPE",
  "main": "grafeo_wasm.js",
${PKG_MODULE_FIELD}  "types": "grafeo_wasm.d.ts",
  "files": [
    "grafeo_wasm.js",
    "grafeo_wasm.d.ts",
    "grafeo_wasm_bg.wasm",
    "grafeo_wasm_bg.wasm.d.ts"
  ],
  "sideEffects": [
    "./grafeo_wasm.js",
    "./snippets/*"
  ]
}
EOF

# Step 2c: optimize with the pinned wasm-opt resolved in the preflight above.
# The three passes left out make the gzipped module larger.
echo "  wasm-opt (-O3)..."
WASM_BG="${OUT_DIR}/grafeo_wasm_bg.wasm"
"$WASM_OPT" -O3 --converge --skip-pass=reorder-functions \
    --skip-pass=local-cse --skip-pass=inlining-optimizing \
    --enable-simd --enable-bulk-memory --enable-nontrapping-float-to-int \
    "$WASM_BG" -o "${WASM_BG}.opt"
mv "${WASM_BG}.opt" "$WASM_BG"

# Step 3: Report sizes
RAW_SIZE=$(stat -c%s "$OUT_DIR/grafeo_wasm_bg.wasm" 2>/dev/null || stat -f%z "$OUT_DIR/grafeo_wasm_bg.wasm")
GZ_SIZE=$(gzip -c "$OUT_DIR/grafeo_wasm_bg.wasm" | wc -c)

echo ""
echo "Output: ${OUT_DIR}/"
echo "  Raw:    $(( RAW_SIZE / 1024 )) KB"
echo "  Gzip:   $(( GZ_SIZE / 1024 )) KB"

# Size thresholds (gzipped bytes) depend on the feature set. Since 0.6.1 the
# packages are built for speed (the `wasm` profile, opt-level s: 1.55x faster
# than the smallest build, 4.8x on inserts, for 18% more bytes), and every
# WASM build uses regex-lite. Measured then: lite 1106 KB, full 1680 KB.
# Before, at opt-level z: lite grew from 740 KB to 936 KB over 0.6.0 and 0.6.1
# (exact decimals, the row-group store and its column encoders, RDF property
# paths), full reached 1591 KB in 0.6.0. The generic code (sorts, hash maps,
# serde) is most of what is left; it shrinks by sharing paths, not by gates.
# 0.6.2's planner rules took lite from 1170 KB to 1249 KB, so its limits rose.
# 0.6.2 also adds external access, CALL with the procedure registry in every
# build, and importRdf in the full package: full measured 1973 KB before
# external access, so its limit was 2048 KB. 0.6.3 measured full at 2064 KB
# (0.6.2 as published: 2020 KB; Rust 1.100 added under 1 KB) and lite at
# 1396 KB, so the limits are 2304 KB and 1536 KB (full has room for about
# five releases growing as 0.6.3 did, 44 KB); each warns 128 KB below.
# 0.6.4, both releases measured on Rust 1.100: 0.6.3 is lite 1410 KB, full
# 2077 KB; 0.6.4 is lite 1421 KB (+12 KB, +0.8%), full 2093 KB (+17 KB,
# +0.8%), all of it features. Lite, gzipped, per feature: close() and its
# session slots 3.1 KB, the typed entity mark 3.1 KB (the engine's column
# types and the `cellTypes` builder, which makes JS values without
# serde_json), openCypher TCK fixes 2.7 KB, nodes and edges built into values
# 2.6 KB, the rest under 1 KB. Lite sits just over the 1408 KB warn line, as
# 0.6.3 did, and under the 1536 KB limit. Later in 0.6.4, the snapshot and
# history retention limits (in every binding) and the query memory limit in
# every build took lite to 1442 KB (1,476,588 bytes), +32 KB (+2.3%) over
# 0.6.3, after boxing the expired snapshot's error saved 9 KB. Late in 0.6.4,
# with the PathBudget trim, lite measures 1520 KB (1,556,604 bytes), +110 KB
# (+7.8%) over 0.6.3, and full 2243 KB (2,296,477 bytes), +166 KB (+8.0%).
# Lite, gzipped, from 1442 KB: the planner and executor performance work 27 KB
# (range scans, top-k, join plans, chunked apply, per-call physical planning),
# selective path patterns 16 KB, the query limits and the query memory limit
# 11 KB, commit and backup paths under load 9 KB, the plan cache and operator
# budgets 5 KB, the rest 10 KB, under 2 KB per change. Lite is 16 KB under its
# 1536 KB limit, full 61 KB under 2304 KB. Two copies stay, as they cost more
# than they weigh: the shortest path search keyed by node and by state, about
# 3 KB gzipped (one key would hold about 1.5x the memory in a search of one
# edge pattern and slow the plain shortest path), and the sort of a chunk's
# adjacency entries by node beside the merge's sort of entries, about 3 KB raw
# (one sort would allocate per node on the write path). Moving the
# type-independent part of the path budget's map and set growth out of its
# generic code saved 2,147 bytes raw (343 gzipped).
# At the end of 0.6.4, lite measures 1580 KB (1,618,009 bytes), +61,405
# bytes (+3.9%) gzipped over the 1520 KB above, from the query and storage
# work since. The limits rise by 128 KB each, to 2432 KB for full and 1664 KB
# for lite, each warning 128 KB below, so CI holds while the trims that follow
# bring the size back down.
# The release's last storage work (columns and history read from the file
# only when a query needs them) took lite to 1,717,580 bytes gzipped, 13,644
# over 1664 KB, so its limit rises once more, by 30 KB to 1694 KB; its
# warning stays at 1536 KB.
# The fixes after it took full to 2,489,717 bytes gzipped, 651 under
# 2432 KB, with more engine and binding fixes to come, so its limit rises
# by 32 KB to 2464 KB; its warning stays at 2304 KB.
# 0.6.5 optimizes with wasm-opt above, so sizes are measured post-opt: lite
# 1,774,158 and full 2,576,246 gzipped, 43,385 and 71,553 over 0.6.4. The
# limits are the 3% line over 0.6.5, warning at the 0.6.5 size.
if [[ "$FEATURES" == *"full"* ]]; then
    WARN_THRESHOLD=2576246   # 0.6.5 gzip
    FAIL_THRESHOLD=2653533   # 0.6.5 + 3%
    LABEL="full profile"
else
    WARN_THRESHOLD=1774158   # 0.6.5 gzip
    FAIL_THRESHOLD=1827382   # 0.6.5 + 3%
    LABEL="browser profile"
fi

# A build no size limit applies to (the rdf spec job in CI): its size is
# reported above, for the record.
if [[ "${SIZE_GATE:-yes}" == "no" ]]; then
    VERDICT="No size gate: ${GZ_SIZE} bytes gzipped"
elif [[ "$GZ_SIZE" -gt "$FAIL_THRESHOLD" ]]; then
    VERDICT="ERROR: ${GZ_SIZE} bytes gzipped exceeds $(( FAIL_THRESHOLD / 1024 )) KB limit (${LABEL})"
elif [[ "$GZ_SIZE" -gt "$WARN_THRESHOLD" ]]; then
    VERDICT="WARNING: ${GZ_SIZE} bytes gzipped exceeds $(( WARN_THRESHOLD / 1024 )) KB threshold (${LABEL})"
else
    VERDICT="OK: ${GZ_SIZE} bytes gzipped (under $(( WARN_THRESHOLD / 1024 )) KB threshold, ${LABEL})"
fi
echo "  $VERDICT"
# In CI the size also shows in the job summary (#583).
if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
    echo "- WASM package (${FEATURES:-default features}): $VERDICT" >> "$GITHUB_STEP_SUMMARY"
fi
if [[ "$VERDICT" == ERROR* ]]; then
    exit 1
fi
