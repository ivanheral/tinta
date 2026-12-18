#!/usr/bin/env bash
# Download a prebuilt PDFium library for the current platform into
# third_party/pdfium/. Used for local development and CI.
#
# Source: https://github.com/bblanchon/pdfium-binaries (prebuilt Chromium PDFium)
set -euo pipefail

DEST="${1:-third_party/pdfium}"
REPO="bblanchon/pdfium-binaries"
# Fallback tag when the GitHub API is unreachable (rate-limited shared runners).
PINNED_TAG="chromium/8206"

os="$(uname -s)"
arch="$(uname -m)"
case "$os" in
  MINGW*|MSYS*|CYGWIN*) plat="win"; lib="pdfium.dll" ;;
  Linux)                plat="linux"; lib="libpdfium.so" ;;
  Darwin)               plat="mac"; lib="libpdfium.dylib" ;;
  *) echo "unsupported OS: $os" >&2; exit 1 ;;
esac
case "$arch" in
  x86_64|AMD64)  a="x64" ;;
  arm64|aarch64) a="arm64" ;;
  *) echo "unsupported arch: $arch" >&2; exit 1 ;;
esac
# macOS universal asset covers both arches
[ "$plat" = "mac" ] && a="univ"

asset="pdfium-${plat}-${a}.tgz"

# Resolve the latest tag; with retries, authenticated when GITHUB_TOKEN is
# present (CI), falling back to the pinned tag so transient 403s/rate limits
# on the unauthenticated API don't break the build.
api_json=""
for attempt in 1 2 3; do
  if [ -n "${GITHUB_TOKEN:-}" ]; then
    api_json="$(curl -fsSL -H "Authorization: Bearer $GITHUB_TOKEN" \
      "https://api.github.com/repos/$REPO/releases/latest")" && break
  else
    api_json="$(curl -fsSL "https://api.github.com/repos/$REPO/releases/latest")" && break
  fi
  sleep $((attempt * 2))
done

tag=""
if [ -n "$api_json" ]; then
  # Read the whole JSON first: piping to `grep -m1` closes early and kills curl (EPIPE).
  tag="$(printf '%s' "$api_json" | sed -nE 's/.*"tag_name": *"([^"]+)".*/\1/p' | head -1)"
fi
if [ -z "$tag" ]; then
  echo "API unavailable, falling back to pinned tag $PINNED_TAG" >&2
  tag="$PINNED_TAG"
fi
# Tag may contain '/' (e.g. chromium/8206) — URL-encode for the download path
enc_tag="$(printf '%s' "$tag" | sed 's|/|%2F|g')"
url="https://github.com/$REPO/releases/download/$enc_tag/$asset"

echo "Fetching $asset ($tag)..."
# Note: avoid $TMPDIR here — some Windows setups block curl writes to it.
tmp="$(dirname "$DEST")/.folio-fetch-tmp"
rm -rf "$tmp"; mkdir -p "$tmp"
trap 'rm -rf "$tmp"' EXIT

downloaded=0
for attempt in 1 2 3; do
  if curl -fsSL --retry 2 -o "$tmp/$asset" "$url"; then
    downloaded=1
    break
  fi
  sleep $((attempt * 2))
done
[ "$downloaded" = "1" ] || { echo "failed to download $url" >&2; exit 1; }

mkdir -p "$DEST"
# The archive nests the library under bin/ (win) or lib/ (linux/mac)
member="$(tar -tzf "$tmp/$asset" | grep -E "(bin|lib)/$lib\$" | head -1)"
tar -xzf "$tmp/$asset" -C "$DEST" --strip-components=1 "$member"
echo "PDFium library: $DEST/$lib"
ls -la "$DEST"