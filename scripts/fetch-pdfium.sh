#!/usr/bin/env bash
# Download a prebuilt PDFium library for the current platform into
# third_party/pdfium/. Used for local development and CI.
#
# Source: https://github.com/bblanchon/pdfium-binaries (prebuilt Chromium PDFium)
set -euo pipefail

DEST="${1:-third_party/pdfium}"
REPO="bblanchon/pdfium-binaries"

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
# Read the whole JSON first: piping to `grep -m1` closes early and kills curl (EPIPE).
api_json="$(curl -fsSL "https://api.github.com/repos/$REPO/releases/latest")"
tag="$(printf '%s' "$api_json" | sed -nE 's/.*"tag_name": *"([^"]+)".*/\1/p' | head -1)"
# Tag may contain '/' (e.g. chromium/8206) — URL-encode for the download path
enc_tag="$(printf '%s' "$tag" | sed 's|/|%2F|g')"
url="https://github.com/$REPO/releases/download/$enc_tag/$asset"

echo "Fetching $asset ($tag)..."
# Note: avoid $TMPDIR here — some Windows setups block curl writes to it.
tmp="$(dirname "$DEST")/.folio-fetch-tmp"
rm -rf "$tmp"; mkdir -p "$tmp"
trap 'rm -rf "$tmp"' EXIT
curl -fsSL -o "$tmp/$asset" "$url"

mkdir -p "$DEST"
# The archive nests the library under bin/ (win) or lib/ (linux/mac)
member="$(tar -tzf "$tmp/$asset" | grep -E "(bin|lib)/$lib\$" | head -1)"
tar -xzf "$tmp/$asset" -C "$DEST" --strip-components=1 "$member"
echo "PDFium library: $DEST/$lib"
ls -la "$DEST"