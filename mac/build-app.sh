#!/bin/bash
# Builds Colibri.app next to start-here.sh, so that a double click on it sets
# colibri up (the first time) and opens its chat in the browser.
#
#   mac/build-app.sh
#
# The app is made on your own Mac, so macOS does not quarantine it and it opens
# without the "unidentified developer" warning. Keep it in the checkout: it
# remembers the checkout's folder, and moving only the app breaks it.
set -euo pipefail

here=$(cd "$(dirname "$0")/.." && pwd)
[ -f "$here/start-here.sh" ] || { echo "start-here.sh not found in $here" >&2; exit 1; }
icon="$here/desktop/src-tauri/icons/icon.icns"
[ -f "$icon" ] || { echo "icon not found: $icon" >&2; exit 1; }

app="$here/Colibri.app"
rm -rf "$app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"

cat > "$app/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key><string>Colibri</string>
    <key>CFBundleDisplayName</key><string>colibrì</string>
    <key>CFBundleIdentifier</key><string>local.colibri.launcher</string>
    <key>CFBundleExecutable</key><string>Colibri</string>
    <key>CFBundleIconFile</key><string>colibri</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleShortVersionString</key><string>1.0</string>
    <key>CFBundleVersion</key><string>1</string>
    <key>LSMinimumSystemVersion</key><string>11.0</string>
    <key>LSApplicationCategoryType</key><string>public.app-category.developer-tools</string>
    <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
PLIST

# The app itself only opens the script in Terminal: the progress, the model
# question and Ctrl+C all happen in that window.
cat > "$app/Contents/MacOS/Colibri" <<'LAUNCH'
#!/bin/sh
dir=$(cd "$(dirname "$0")/../Resources" && pwd)
exec /usr/bin/open -a Terminal "$dir/start.command"
LAUNCH
chmod +x "$app/Contents/MacOS/Colibri"

cp "$icon" "$app/Contents/Resources/colibri.icns"

# The checkout's path is written in once, quoted for the shell.
{
    printf 'REPO=%q\n' "$here"
    cat <<'SCRIPT'
#!/bin/bash
# colibrì on macOS: checks the Mac, then runs start-here.sh. The first run sets
# colibri up (it asks which model: Return takes the recommendation, and the
# download can be stopped and resumed); later runs start the chat straight away.
# Ctrl+C in this window stops colibri.

cd "$REPO" 2>/dev/null || {
    echo "colibri is not at: $REPO"
    echo "Run mac/build-app.sh again in the checkout, then open Colibri.app."
    read -r -p "Press Return to close. " _
    exit 1
}
clear
echo "colibrì on macOS"
echo "Checkout: $REPO"
echo

if [ "$(uname -s)" = Darwin ] && ! xcode-select -p >/dev/null 2>&1; then
    echo "The Command Line Tools are needed to build the engine."
    echo "macOS is opening their installer. When it has finished, open Colibri again."
    xcode-select --install 2>/dev/null || true
    read -r -p "Press Return to close. " _
    exit 1
fi

if command -v brew >/dev/null 2>&1; then
    if ! [ -f "$(brew --prefix libomp 2>/dev/null)/lib/libomp.dylib" ]; then
        echo "libomp (OpenMP) is not installed. Without it the engine runs on one core."
        printf "Install it with Homebrew now? [Y/n] "
        read -r answer
        case "$answer" in
            n|N|no|NO) echo "Skipped: continuing on one core." ;;
            *) brew install libomp || echo "libomp install failed: continuing on one core." ;;
        esac
        echo
    fi
else
    echo "Homebrew is not installed. Setup needs Python 3.10 or newer, and"
    echo "Homebrew (https://brew.sh) is the easiest way to get it. Setup will say if it is missing."
    echo
fi

# Apple Silicon settings, from the project's own Mac Studio measurements
# (docs/METAL-M1ULTRA-FMT2-REPORT.md, docs/ENVIRONMENT.md). They are plain
# environment variables: unset them to return to the defaults.
if [ "$(uname -s)" = Darwin ] && [ "$(uname -m)" = arm64 ]; then
    export METAL=1 ARCH=native COLI_METAL=1 DIRECT=1 PIPE=1
    mem_bytes=$(sysctl -n hw.memsize 2>/dev/null || echo 0)
    perf=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || echo "?")
    eff=$(sysctl -n hw.perflevel1.physicalcpu 2>/dev/null || echo "?")
    echo "Apple Silicon: $perf performance + $eff efficiency cores, $((mem_bytes / 1073741824)) GB RAM, macOS $(sw_vers -productVersion 2>/dev/null)"
    echo "Engine: Metal GPU, native build, direct SSD reads, async expert loads."
    echo

    # macOS keeps part of unified memory back from the GPU by default. Raising
    # the limit lets more of a large model stay on the GPU. It resets at restart.
    if [ "$mem_bytes" -ge 34359738368 ]; then
        current=$(sysctl -n iogpu.wired_limit_mb 2>/dev/null || echo 0)
        suggested=$(( mem_bytes / 1048576 - 10240 ))
        if [ "$current" -eq 0 ]; then
            echo "GPU memory limit: macOS default. Raising it to ${suggested} MB leaves 10 GB for macOS."
            printf "Raise it now? Needs your password, resets at restart [y/N] "
            read -r answer
            case "$answer" in
                y|Y|yes|YES) sudo sysctl "iogpu.wired_limit_mb=$suggested" && echo "GPU memory limit set to ${suggested} MB." ;;
                *) echo "Left at the default." ;;
            esac
            echo
        fi
    fi
fi

# caffeinate keeps the Mac awake during the download and the chat.
if command -v caffeinate >/dev/null 2>&1; then
    caffeinate -i ./start-here.sh
else
    ./start-here.sh
fi
status=$?
if [ "$status" -ne 0 ]; then
    echo
    echo "Setup stopped (exit $status). Read the message above, fix it, then open Colibri again."
    read -r -p "Press Return to close. " _
fi
exit "$status"
SCRIPT
} > "$app/Contents/Resources/start.command"
chmod +x "$app/Contents/Resources/start.command"

echo "Built: $app"
echo "Double-click Colibri.app to start. The first run sets colibri up and downloads a model."
