#!/bin/bash
# Installs colibrì on an Apple Silicon Mac in three steps:
#   1. the source checkout goes to ~/colibri (or the folder you are in already);
#   2. the Command Line Tools, Homebrew libomp and a Python 3.10+ are checked;
#   3. Colibri.app is built and copied to ~/Applications.
#
#   mac/install.sh              # from a checkout
#   mac/install.sh --uninstall  # removes the app (the checkout stays)
#
# The app stores the checkout's path, so the checkout must stay where it is.
# To update, run `git pull` in it, then mac/install.sh again.
set -euo pipefail

app_dest="$HOME/Applications/Colibri.app"
repo_url="https://github.com/Mr-OpenR/colibri"

if [ "${1:-}" = "--uninstall" ]; then
    rm -rf "$app_dest"
    echo "Removed $app_dest. The checkout is untouched."
    exit 0
fi

[ "$(uname -s)" = Darwin ] || { echo "This installer is for macOS." >&2; exit 1; }
if [ "$(uname -m)" != arm64 ]; then
    echo "Note: this Mac is not Apple Silicon. colibrì installs and runs on the CPU, without the Metal settings."
fi

# Homebrew may be installed but off the PATH of this shell.
for brew_bin in /opt/homebrew/bin/brew /usr/local/bin/brew; do
    if [ -x "$brew_bin" ] && ! command -v brew >/dev/null 2>&1; then
        eval "$("$brew_bin" shellenv)"
    fi
done

# 1. The checkout.
here=$(cd "$(dirname "$0")/.." && pwd)
if [ -f "$here/start-here.sh" ] && [ -d "$here/.git" ]; then
    checkout="$here"
else
    checkout="$HOME/colibri"
    if [ ! -d "$checkout/.git" ]; then
        [ ! -e "$checkout" ] || { echo "$checkout exists but is not a colibri checkout. Move it, then run this again." >&2; exit 1; }
        command -v git >/dev/null 2>&1 || { echo "git is missing: run xcode-select --install, then this again." >&2; exit 1; }
        echo "Cloning colibrì into $checkout ..."
        git clone --depth 1 "$repo_url" "$checkout"
    fi
fi
echo "Checkout: $checkout"

# 2. Prerequisites.
if ! xcode-select -p >/dev/null 2>&1; then
    echo "The Command Line Tools are needed. macOS is opening their installer."
    echo "When it has finished, run this installer again."
    xcode-select --install 2>/dev/null || true
    exit 1
fi

if ! command -v brew >/dev/null 2>&1; then
    echo "Homebrew is not installed. Install it from https://brew.sh, then run this installer again."
    echo "It provides libomp (multi-core speed) and Python 3.10 or newer."
    exit 1
fi

if ! [ -f "$(brew --prefix libomp 2>/dev/null)/lib/libomp.dylib" ]; then
    echo "Installing libomp (multi-core speed) ..."
    brew install libomp
fi

python_ok() { "$1" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; }
if ! { python_ok python3 || python_ok "$(brew --prefix python@3.13 2>/dev/null)/bin/python3.13"; }; then
    echo "Installing Python 3.13 ..."
    brew install python@3.13
fi

# 3. The app, built in the checkout and then copied out.
"$checkout/mac/build-app.sh"
mkdir -p "$HOME/Applications"
rm -rf "$app_dest"
cp -R "$checkout/Colibri.app" "$app_dest"
xattr -dr com.apple.quarantine "$app_dest" 2>/dev/null || true

echo
echo "Installed: $app_dest"
echo "Open Colibri from ~/Applications, or with Spotlight. The first run sets colibrì up and downloads a model."
echo "To remove it later: $checkout/mac/install.sh --uninstall"
