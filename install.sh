#!/bin/sh
# colibri: install the terminal (the colibri command, with a Python of its own) on Linux or macOS.
#
#   curl -fsSL https://raw.githubusercontent.com/JustVugg/colibri/main/install.sh | sh
#
# Then `colibri launch` picks a model, fetches the engine for this computer and the model, and serves it.
# Nothing is compiled and nothing else is installed: no Python, no compiler, no CUDA toolkit.
#
#   COLIBRI_FEED=DIR|URL   where the release's files are (default: the newest release on GitHub)
#   COLIBRI_HOME=DIR       where colibri keeps its files (default: ~/.local/share/colibri, macOS:
#                          ~/Library/Application Support/colibri)
#   COLIBRI_NO_LAUNCH=1    install only; do not start `colibri launch` afterwards
set -eu

say() { printf '%s\n' "$*"; }
fail() { printf 'colibri install: %s\n' "$*" >&2; exit 1; }

case "$(uname -s)" in
  Linux) os=linux ;;
  Darwin) os=macos ;;
  *) fail "this script is for Linux and macOS; on Windows run install.ps1 (see the README)" ;;
esac
case "$(uname -m)" in
  x86_64|amd64) arch=x86_64 ;;
  aarch64|arm64) arch=$([ "$os" = macos ] && echo arm64 || echo aarch64) ;;
  *) fail "no colibri terminal for $(uname -m)" ;;
esac
platform="$os-$arch"
[ "$platform" = macos-x86_64 ] && fail "colibri runs on Apple silicon Macs (arm64), not on Intel Macs"

if [ -n "${COLIBRI_HOME:-}" ]; then home=$COLIBRI_HOME
elif [ "$os" = macos ]; then home="$HOME/Library/Application Support/colibri"
else home="${XDG_DATA_HOME:-$HOME/.local/share}/colibri"; fi
feed=${COLIBRI_FEED:-https://github.com/JustVugg/colibri/releases/latest/download}

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT INT TERM

fetch() {   # fetch NAME DEST: a file of the release, from a URL or a folder
  case "$feed" in
    http://*|https://*)
      if command -v curl >/dev/null 2>&1; then curl -fL --retry 3 --progress-bar -o "$2" "$feed/$1"
      elif command -v wget >/dev/null 2>&1; then wget -q --show-progress -O "$2" "$feed/$1"
      else fail "neither curl nor wget is installed"; fi ;;
    *) cp "$feed/$1" "$2" ;;
  esac
}

sha256() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1
  else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

say "colibri: installing the terminal for $platform into $home"
fetch colibri-components.json "$work/index.json" || fail "could not read the release's index from $feed"
fetch colibri-components.json.sig "$work/index.json.sig" || fail "the release's index has no signature"
fetch colibri-terminals.txt "$work/terminals.txt" || fail "the release lists no terminals"

# "platform archive sha256", one terminal a line (the signed index holds the same; checked below)
line=$(grep "^$platform " "$work/terminals.txt" | head -1)
[ -n "$line" ] || fail "the release has no terminal for $platform"
archive=$(printf '%s' "$line" | cut -d' ' -f2)
want=$(printf '%s' "$line" | cut -d' ' -f3)

say "  $archive"
fetch "$archive" "$work/$archive" || fail "could not fetch $archive"
got=$(sha256 "$work/$archive")
[ "$got" = "$want" ] || fail "$archive: its SHA-256 is not the index's ($got)"

mkdir -p "$work/unpacked"
tar xzf "$work/$archive" -C "$work/unpacked"
top=$(ls "$work/unpacked")
# the terminal's own Python checks the index's signature with the keys it carries: a release nobody has signed
# yet installs nothing. This first install trusts the download from GitHub over HTTPS, as it trusts this script;
# every update after it (colibri update) is checked by the terminal already installed.
COLIBRI_TERMINAL=1 "$work/unpacked/$top/bin/colibri" verify-index "$work/index.json" --archive "$work/$archive" \
  || fail "the release's index is not signed by colibri's key: nothing installed"

mkdir -p "$home"
rm -rf "$home/terminal.old"
[ -d "$home/terminal" ] && mv "$home/terminal" "$home/terminal.old"
mv "$work/unpacked/$top" "$home/terminal"
rm -rf "$home/terminal.old"

# the colibri command on the PATH: it takes an update `colibri update` staged, then runs the terminal; when the update
# stopped a model to start it again on the new terminal (exit 75), it does so: colibri launch --again
bindir="$HOME/.local/bin"
mkdir -p "$bindir"
cat > "$bindir/colibri" <<SHIM
#!/bin/sh
home="$home"
COLI_SETUP_HOME="\$home"; export COLI_SETUP_HOME
COLIBRI_SHIM=2; export COLIBRI_SHIM
if [ -d "\$home/terminal.next" ]; then
  rm -rf "\$home/terminal.old"; mv "\$home/terminal" "\$home/terminal.old" && mv "\$home/terminal.next" "\$home/terminal" && rm -rf "\$home/terminal.old"
fi
"\$home/terminal/bin/colibri" "\$@"
rc=\$?
if [ "\$rc" = 75 ]; then exec "$bindir/colibri" launch --again; fi
exit "\$rc"
SHIM
chmod 755 "$bindir/colibri"
if [ -n "${COLIBRI_FEED:-}" ]; then
  case "$feed" in
    http://*|https://*|/*) ;;
    *) feed="$PWD/$feed" ;;
  esac
  printf '%s\n' "$feed" > "$home/feed"
else
  rm -f "$home/feed"
fi

say ""
say "colibri is installed: $bindir/colibri"
case ":$PATH:" in
  *":$bindir:"*) ;;
  *) say "  $bindir is not on your PATH yet: open a new terminal, or run"
     say "    export PATH=\"$bindir:\$PATH\"" ;;
esac
say "  colibri launch      choose a model and run it"
say "  colibri update      the newest engine and terminal"
say "  colibri --help      every command"

if [ -z "${COLIBRI_NO_LAUNCH:-}" ] && [ -t 1 ] && [ -r /dev/tty ]; then
  say ""
  exec "$bindir/colibri" launch < /dev/tty
fi
