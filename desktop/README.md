# colibrì desktop

The chat page (`ui/`, the one `coli ui` serves) in a window of its own. The
window is a Tauri v2 shell with no second frontend: it shows the same page the
browser does, served by the same `ui/server.py`. The model stays where the user
put it: the window starts and stops colibri's server, it does not carry one.

<p align="center">
  <img src="../docs/media/desktop/desktop-chat.png" width="900" alt="the colibri window on Windows: the chat page, a question, the reasoning folded, the answer and its speed">
</p>
<p align="center"><em>The window on Windows, its page talking to Qwen3.8-Flash-Next on a CPU-only server through an ssh tunnel.</em></p>

## What it does when it opens

1. It finds colibri: the terminal bundle an installer put in its resources
   (its own Python and `coli`), else `coli` next to the program (a release
   archive) or above it (this checkout, from `desktop/src-tauri/target/release`).
   `COLIBRI_COLI` names it by hand.
2. Without a terminal bundle it finds Python 3: `py -3`, `python`, `python3`,
   then the usual install folders on Windows (python.org, Anaconda, Miniconda).
   `COLI_PYTHON` names it by hand.
3. It finds the colibri server:
   - one that runs already, the one `coli setup` configured or one on
     `127.0.0.1:8000`, is used as it is (a server another colibri started says
     which folder it runs from);
   - otherwise it runs `coli start --no-ui` (the API alone: this window shows
     the chat, so the server starts no chat UI of its own on port + 790), waits
     for the model to load and shows how long it has been loading;
   - with nothing set up the page opens on *Start*: a model to choose, a GGUF
     of one's own, the context, who may use it. colibri downloads the engine
     package for the machine and the model, measures which backend is faster
     there and starts it (`colibri launch`, the same steps). *Share* shows the
     addresses, the API key and the settings other apps need.
4. It serves the chat page with `ui/server.py` on `127.0.0.1:18790` (the next
   free port up to 18799 when another program holds it) and shows it. The port
   stays the same from one start to the next because the page keeps its
   conversations in the browser storage of its address.

Closing the window stops the page's server, and the colibri server too when it
was the window or its page that started it (`coli stop`), unless the settings
keep it serving. A server that was already running keeps running.

Links that leave colibri open in the system's browser.

## Another server

```sh
colibri-desktop --backend http://127.0.0.1:8000
```

or `COLIBRI_BACKEND` in the environment: the window then starts nothing and
stops nothing, and waits for that address when it does not answer yet. An ssh
tunnel to a server on another machine works the same way.

## Logs

The page's server writes to `ui.log` in the window's folder for this run: on Linux
`$XDG_RUNTIME_DIR/colibri-desktop/<process id>` (else `~/.cache/colibri-desktop/<process id>`),
on macOS `$TMPDIR/colibri-desktop/<process id>`, on Windows `%TEMP%\colibri-desktop\<process id>`.
The folder is the user's alone (mode 0700 on Linux and macOS); an update waits in it too. The
colibri server it starts writes where `coli start` always does (`coli logs`).

## In the release archives

Every archive carries the program next to `coli`: `colibri-desktop.exe` on
Windows, `colibri-desktop` on Linux and macOS. Windows has the WebView2 runtime
it needs (part of Windows 10 and 11); Linux needs WebKitGTK 4.1
(`libwebkit2gtk-4.1-0` on Debian and Ubuntu).

## The installers

Every release also has the program as an installer, with the terminal bundle
(colibri's launcher and a Python of its own, `tools/release_components.py
terminal`) inside it, so nothing else needs installing; the engine package for
the machine comes at the first start, as it does for the terminal:

| system | file | installs to |
|---|---|---|
| Windows | `colibri-<version>-windows-x86_64-setup.exe` | `%LOCALAPPDATA%\colibrì`, for the user's own account (no administrator) |
| macOS (Apple silicon) | `colibri-<version>-macos-arm64.dmg` | `colibri.app`, dragged to Applications |
| Linux x86-64 | `colibri-<version>-linux-x86_64.deb`, `.AppImage` | `/usr/bin/colibri-desktop` and `/usr/lib/colibri`; the AppImage runs where it is |
| Linux aarch64 | `colibri-<version>-linux-aarch64.deb` | as above |

They are not signed yet. Windows shows "Windows protected your PC" the first
time: *More info*, then *Run anyway*. macOS says the app is from an
unidentified developer: System Settings, Privacy & Security, *Open Anyway*.
`SHA256SUMS.txt` in the release has each file's checksum.

### Updates

The app checks the release's index once a day (Settings, *Check for updates*, any time). When a newer release
is out, a bar above *Start* says so, and *Update now*:

1. downloads that release's installer for this system and checks its size and SHA-256 against the signed index
   (`colibri-components.json`, signed on the maintainer's machine; the installers are listed there with the engine
   packages and the terminal bundles);
2. stops the model this install serves, closes the window and installs the new version over this one: the NSIS
   installer in passive mode on Windows, the new `colibri.app` in place of the old one on macOS, the new AppImage
   in place of this one, or the `.deb` through the package manager (it asks for the password);
3. opens the new version, which takes the engine package of its own version (`coli update`: tried before it is
   used, the model started again on it).

The models, the presets and the settings stay where they are. The window runs the update's script only from the
folder it gave the page for it (`COLIBRI_DESKTOP_UPDATE`), once it has closed.

The release workflow builds them (`.github/workflows/release.yml`, after the
terminal bundle) with the Tauri CLI and `src-tauri/bundle.json`, then installs
or unpacks each one and runs the terminal inside it. By hand, with the
platform's terminal bundle unpacked as `desktop/terminal`:

```sh
cd desktop/src-tauri
echo '{"version": "2.5.0"}' > version.json
npx @tauri-apps/cli@2.13.0 build --config bundle.json --config version.json --bundles nsis   # dmg; deb,appimage
```

## Build

```sh
cd desktop/src-tauri
cargo build --release
```

The program lands in `desktop/src-tauri/target/release/`; run from there, it
finds `c/coli` and `ui/server.py` of this checkout. On Linux the build needs
`libwebkit2gtk-4.1-dev`.

## Validation

```sh
cargo fmt --manifest-path src-tauri/Cargo.toml --check
cargo clippy --manifest-path src-tauri/Cargo.toml -- -D warnings
```
