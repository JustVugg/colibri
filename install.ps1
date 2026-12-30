# colibri: install the terminal (the colibri command, with a Python of its own) on Windows.
#
#   powershell -ExecutionPolicy Bypass -c "irm https://raw.githubusercontent.com/JustVugg/colibri/main/install.ps1 | iex"
#
# Then `colibri launch` picks a model, fetches the engine for this computer and the model, and serves it.
# Nothing is compiled and nothing else is installed: no Python, no compiler, no CUDA toolkit. No administrator
# rights: everything goes under %LOCALAPPDATA%\colibri, and its bin folder onto your PATH.
#
#   -Feed DIR|URL   where the release's files are (default: the newest release on GitHub); also COLIBRI_FEED
#   -NoLaunch       install only; do not start `colibri launch` afterwards
#   -NoShortcuts    leave the PATH and the Start menu as they are (a test install)
param([string]$Feed = $env:COLIBRI_FEED, [switch]$NoLaunch, [switch]$NoShortcuts)
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

function Fail($text) { Write-Host "colibri install: $text" -ForegroundColor Red; exit 1 }

if (-not [Environment]::Is64BitOperatingSystem) { Fail "colibri needs 64-bit Windows" }
# A native ARM64 shell takes the arm64 terminal; an x64 one (emulated, or on x64 Windows) the x86-64's.
if ($env:PROCESSOR_ARCHITECTURE -eq "ARM64") { $platform = "windows-arm64" } else { $platform = "windows-x86_64" }
$home_ = if ($env:COLI_SETUP_HOME) { $env:COLI_SETUP_HOME } else { Join-Path $env:LOCALAPPDATA "colibri" }
$customFeed = [bool]$Feed
if (-not $Feed) { $Feed = "https://github.com/JustVugg/colibri/releases/latest/download" }
$local = -not ($Feed -match "^https?://")
if ($local) { $Feed = (Resolve-Path -LiteralPath $Feed).ProviderPath }

$work = Join-Path ([IO.Path]::GetTempPath()) ("colibri-install-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $work | Out-Null

function Fetch($name, $dest) {
  if ($local) { Copy-Item -LiteralPath (Join-Path $Feed $name) $dest }
  else { Invoke-WebRequest -UseBasicParsing -Uri "$Feed/$name" -OutFile $dest -Headers @{ "User-Agent" = "colibri-install" } }
}

try {
  Write-Host "colibri: installing the terminal for $platform into $home_"
  try { Fetch "colibri-components.json" (Join-Path $work "index.json") } catch { Fail "could not read the release's index from $Feed" }
  try { Fetch "colibri-components.json.sig" (Join-Path $work "index.json.sig") } catch { Fail "the release's index has no signature" }
  try { Fetch "colibri-terminals.txt" (Join-Path $work "terminals.txt") } catch { Fail "the release lists no terminals" }

  $line = Get-Content (Join-Path $work "terminals.txt") | Where-Object { $_ -like "$platform *" } | Select-Object -First 1
  if (-not $line) { Fail "the release has no terminal for $platform" }
  $parts = $line -split " "
  $archive, $want = $parts[1], $parts[2]
  Write-Host "  $archive"
  $zip = Join-Path $work $archive
  try { Fetch $archive $zip } catch { Fail "could not fetch $archive" }
  $got = (Get-FileHash -Algorithm SHA256 $zip).Hash.ToLower()
  if ($got -ne $want) { Fail "$archive`: its SHA-256 is not the index's ($got)" }

  $unpacked = Join-Path $work "unpacked"
  New-Item -ItemType Directory -Path $unpacked | Out-Null
  # tar.exe (part of Windows 10 1803 and later) unpacks a zip many times faster than Expand-Archive
  $tar = Join-Path $env:WINDIR "System32\tar.exe"
  if (Test-Path $tar) { & $tar -xf $zip -C $unpacked }
  if (-not (Test-Path $tar) -or $LASTEXITCODE -ne 0) { Expand-Archive -Force -Path $zip -DestinationPath $unpacked }
  $top = Get-ChildItem $unpacked | Select-Object -First 1
  # the terminal's own Python checks the index's signature with the keys it carries: a release nobody has signed
  # yet installs nothing. This first install trusts the download from GitHub over HTTPS, as it trusts this script;
  # every update after it (colibri update) is checked by the terminal already installed.
  $env:COLIBRI_TERMINAL = "1"
  & (Join-Path $top.FullName "bin\colibri.cmd") verify-index (Join-Path $work "index.json") --archive $zip
  if ($LASTEXITCODE -ne 0) { Fail "the release's index is not signed by colibri's key: nothing installed" }

  New-Item -ItemType Directory -Force -Path $home_ | Out-Null
  $terminal = Join-Path $home_ "terminal"
  $old = Join-Path $home_ "terminal.old"
  if (Test-Path $old) { Remove-Item -Recurse -Force $old }
  if (Test-Path $terminal) { Rename-Item $terminal "terminal.old" }
  Move-Item $top.FullName $terminal
  if (Test-Path $old) { Remove-Item -Recurse -Force $old -ErrorAction SilentlyContinue }

  # the colibri command on the PATH: it takes an update `colibri update` staged, then runs the terminal; when the
  # update stopped a model to start it again on the new terminal (exit 75), it does so: colibri launch --again.
  # It finds the home folder from its own place (bin's parent) at run time: a path written into it would go
  # through the ASCII file and cmd's code page, and a user name with an accent or in another script broke (#3567)
  $bin = Join-Path $home_ "bin"
  New-Item -ItemType Directory -Force -Path $bin | Out-Null
  $shim = @"
@echo off
setlocal
for %%I in ("%~dp0..") do set "COLI_SETUP_HOME=%%~fI"
set "COLIBRI_SHIM=2"
if exist "%COLI_SETUP_HOME%\terminal.next\" (
  if exist "%COLI_SETUP_HOME%\terminal.old\" rmdir /s /q "%COLI_SETUP_HOME%\terminal.old"
  move "%COLI_SETUP_HOME%\terminal" "%COLI_SETUP_HOME%\terminal.old" > nul && move "%COLI_SETUP_HOME%\terminal.next" "%COLI_SETUP_HOME%\terminal" > nul
  if exist "%COLI_SETUP_HOME%\terminal.old\" rmdir /s /q "%COLI_SETUP_HOME%\terminal.old"
)
call "%COLI_SETUP_HOME%\terminal\bin\colibri.cmd" %*
if "%ERRORLEVEL%"=="75" goto again
exit /b %ERRORLEVEL%
:again
call "%~f0" launch --again
exit /b %ERRORLEVEL%
"@
  Set-Content -Path (Join-Path $bin "colibri.cmd") -Value $shim -Encoding ASCII
  $feedFile = Join-Path (Resolve-Path -LiteralPath $home_).ProviderPath "feed"
  if ($customFeed) {
    # UTF-8 without a byte-order mark (what setup_components reads): a local feed's folder can have any name
    [IO.File]::WriteAllText($feedFile, $Feed, (New-Object System.Text.UTF8Encoding($false)))
  } elseif (Test-Path -LiteralPath $feedFile -PathType Leaf) {
    Remove-Item -LiteralPath $feedFile
  }

  $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
  if (-not $NoShortcuts -and -not (($userPath -split ";") -contains $bin)) {
    [Environment]::SetEnvironmentVariable("Path", ($bin + ";" + $userPath).TrimEnd(";"), "User")
  }
  $env:Path = "$bin;$env:Path"

  # a Start menu entry that opens colibri launch in a terminal
  if (-not $NoShortcuts) { try {
    $menu = Join-Path ([Environment]::GetFolderPath("Programs")) "colibri.lnk"
    $ws = New-Object -ComObject WScript.Shell
    $lnk = $ws.CreateShortcut($menu)
    $lnk.TargetPath = "$env:WINDIR\System32\cmd.exe"
    $lnk.Arguments = "/k `"$bin\colibri.cmd`" launch"
    $lnk.WorkingDirectory = $env:USERPROFILE
    $lnk.Description = "colibri launch: choose a model and run it"
    $lnk.Save()
  } catch { } }

  Write-Host ""
  Write-Host ("colibri is installed: $bin\colibri.cmd" + $(if ($NoShortcuts) { "" } else { " (on your PATH from new terminals)" }))
  Write-Host ("  colibri launch      choose a model and run it" + $(if ($NoShortcuts) { "" } else { " (also in the Start menu: colibri)" }))
  Write-Host "  colibri update      the newest engine and terminal"
  Write-Host "  colibri --help      every command"
} finally {
  Remove-Item -Recurse -Force $work -ErrorAction SilentlyContinue
}

if (-not $NoLaunch -and -not $env:COLIBRI_NO_LAUNCH -and [Environment]::UserInteractive -and -not [Console]::IsInputRedirected) {
  Write-Host ""
  & (Join-Path $home_ "bin\colibri.cmd") launch
}
