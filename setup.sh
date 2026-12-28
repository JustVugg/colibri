#!/bin/sh
# colibri: install the colibri command and start `colibri launch` (Linux, macOS). Runs install.sh beside this file,
# with the feed folder beside it when there is one (a build to try before it is published).
here=$(cd "$(dirname "$0")" && pwd)
if [ -z "${COLIBRI_FEED:-}" ] && [ -f "$here/feed/colibri-components.json" ]; then
  COLIBRI_FEED="$here/feed"; export COLIBRI_FEED
fi
exec sh "$here/install.sh" "$@"
