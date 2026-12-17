#!/bin/bash
# Build the Party installer for macOS.
# Usage:
#   ./osx.sh          - build and sign dist/party-<version>.pkg (nothing is uploaded)
#   ./osx.sh notarize - the same, then have Apple notarize it and staple the ticket
#
# The package installs:
#   /usr/local/lib/party/        the compiler (Python source) and an uninstall script
#   /usr/local/bin/party         the command
# Party needs python3 (3.9 or newer) and cc on the machine; Apple's command
# line tools (xcode-select --install) provide both.

set -e

MODE="${1:-build}"
case "$MODE" in build|notarize) ;; *) echo "osx.sh: unknown mode '$MODE' (build | notarize)" >&2; exit 2 ;; esac

export NOTARY_TOOL_KEYCHAIN_PROFILE="${NOTARY_TOOL_KEYCHAIN_PROFILE:-camouflage}"
INSTALLER_IDENTITY="${INSTALLER_IDENTITY:-Developer ID Installer: Camouflage Networks, Inc. (L9JA79SL8T)}"
APP_NAME="Party"
BUNDLE_ID="org.partylang.party"
PREFIX="/usr/local"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"
VERSION=$(sed -n 's/^__version__ = "\(.*\)"$/\1/p' party/__init__.py)
if [ -z "$VERSION" ]; then
    echo "error: could not read the version from party/__init__.py" >&2
    exit 1
fi

t0=$(date +%s)
step() { echo; echo "[osx.sh +$(( $(date +%s) - t0 ))s] $*"; echo "========================================="; }

step "Building $APP_NAME v$VERSION"
mkdir -p dist
PKG_PATH="$SCRIPT_DIR/dist/party-$VERSION.pkg"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
stage="$work/stage"; scripts="$work/scripts"; resources="$work/resources"; parts="$work/parts"
mkdir -p "$stage$PREFIX/lib/party" "$stage$PREFIX/bin" "$scripts" "$resources" "$parts"

step "Staging the files..."
# The compiler is Python source; its runtime library and its versions of the
# standard library modules travel as source too, and are compiled into each
# program. No caches, no Finder metadata.
cp -R party "$stage$PREFIX/lib/party/party"
find "$stage" -name "__pycache__" -type d -prune -exec rm -rf {} +
find "$stage" -name ".DS_Store" -delete
cp LICENSE THIRD-PARTY-NOTICES.md "$stage$PREFIX/lib/party/"

cat > "$stage$PREFIX/bin/party" <<'LAUNCHER'
#!/bin/sh
# Party: compiles Python straight to ARM64 assembly. https://github.com/partylang/party
# Runs the compiler with the python3 that is first on PATH, so that inside a
# virtual environment `party --hybrid` uses that environment. Set PARTY_PYTHON
# to choose another interpreter.
PARTY_HOME="${PARTY_HOME:-/usr/local/lib/party}"
if [ -n "$PARTY_PYTHON" ]; then
    python="$PARTY_PYTHON"
elif command -v python3 >/dev/null 2>&1; then
    python=python3
else
    echo "party: python3 was not found. Install Apple's command line tools: xcode-select --install" >&2
    exit 127
fi
PYTHONPATH="$PARTY_HOME${PYTHONPATH:+:$PYTHONPATH}" exec "$python" -m party "$@"
LAUNCHER
chmod 755 "$stage$PREFIX/bin/party"

cat > "$stage$PREFIX/lib/party/uninstall.sh" <<UNINSTALL
#!/bin/sh
# Removes what the Party package installed. Run with sudo.
rm -f "$PREFIX/bin/party"
rm -rf "$PREFIX/lib/party"
pkgutil --forget "$BUNDLE_ID" >/dev/null 2>&1 || true
echo "Party is removed."
UNINSTALL
chmod 755 "$stage$PREFIX/lib/party/uninstall.sh"
xattr -cr "$stage"

# The package must carry what the repository has: the command, the compiler,
# its runtime and its library modules. A package without them is a broken release.
for f in bin/party lib/party/party/cli.py lib/party/party/rt.py lib/party/party/lib/math.py lib/party/party/accel.py lib/party/party/cups.py lib/party/party/torch/__init__.py lib/party/THIRD-PARTY-NOTICES.md $(cd "$SCRIPT_DIR" && ls party/numpy/*.s party/yaml/*.s | sed "s|^|lib/party/|"); do
    [ -f "$stage$PREFIX/$f" ] || { echo "the package is missing $PREFIX/$f" >&2; exit 1; }
done

cat > "$scripts/postinstall" <<'PSCRIPT'
#!/bin/bash
# Runs as root when the package finishes installing. Never fail the install.
# The files belong to root, so users cannot write Python's cache next to them:
# make it now, for the system Python. Other Pythons work too, a little slower
# to start.
if [ -x /usr/bin/python3 ]; then
    /usr/bin/python3 -m compileall -q /usr/local/lib/party/party >/dev/null 2>&1 || true
fi
exit 0
PSCRIPT
chmod 755 "$scripts/postinstall"

step "Building the component package..."
COPYFILE_DISABLE=1 pkgbuild --root "$stage" \
    --identifier "$BUNDLE_ID" \
    --version "$VERSION" \
    --install-location "/" \
    --ownership recommended \
    --scripts "$scripts" \
    "$parts/party.pkg"

step "Building the installer..."
cp LICENSE "$resources/LICENSE.txt"
cat > "$resources/welcome.html" <<WELCOME
<html><body style="font-family: -apple-system, Helvetica, sans-serif; font-size: 13px; line-height: 1.5">
<h2>Party $VERSION</h2>
<p>Party compiles Python straight to ARM64 assembly: you give it a Python file, it gives you a native binary.</p>
<p>This installs the <code>party</code> command in <code>/usr/local/bin</code> and the compiler in <code>/usr/local/lib/party</code>.</p>
<p>Party needs <code>python3</code> (3.9 or newer) and <code>cc</code>. Apple's command line tools provide both: <code>xcode-select --install</code>.</p>
</body></html>
WELCOME
cat > "$resources/conclusion.html" <<CONCLUSION
<html><body style="font-family: -apple-system, Helvetica, sans-serif; font-size: 13px; line-height: 1.5">
<h2>Party is installed</h2>
<p>Open a new terminal and try it:</p>
<pre>echo 'print(sum(i * i for i in range(10)))' &gt; hello.py
party hello.py
./hello</pre>
<p>Documentation: <a href="https://github.com/partylang/party">github.com/partylang/party</a></p>
<p>To remove it later: <code>sudo /usr/local/lib/party/uninstall.sh</code></p>
</body></html>
CONCLUSION
cat > "$work/distribution.xml" <<DIST
<?xml version="1.0" encoding="utf-8"?>
<installer-gui-script minSpecVersion="2">
    <title>$APP_NAME</title>
    <organization>org.partylang</organization>
    <domains enable_localSystem="true"/>
    <options customize="never" require-scripts="false" hostArchitectures="arm64"/>
    <welcome file="welcome.html" mime-type="text/html"/>
    <license file="LICENSE.txt"/>
    <conclusion file="conclusion.html" mime-type="text/html"/>
    <choices-outline>
        <line choice="default">
            <line choice="$BUNDLE_ID"/>
        </line>
    </choices-outline>
    <choice id="default"/>
    <choice id="$BUNDLE_ID" visible="false">
        <pkg-ref id="$BUNDLE_ID"/>
    </choice>
    <pkg-ref id="$BUNDLE_ID" version="$VERSION" onConclusion="none">party.pkg</pkg-ref>
</installer-gui-script>
DIST

rm -f "$PKG_PATH"
productbuild --distribution "$work/distribution.xml" \
    --resources "$resources" \
    --package-path "$parts" \
    --sign "$INSTALLER_IDENTITY" \
    --timestamp \
    "$PKG_PATH"

step "Verifying the signature..."
pkgutil --check-signature "$PKG_PATH"
echo "PKG created at: $PKG_PATH"

if [ "$MODE" = notarize ]; then
    step "Notarizing the installer..."
    echo "Uploading to Apple - this may take several minutes..."
    xcrun notarytool submit "$PKG_PATH" \
        --keychain-profile "$NOTARY_TOOL_KEYCHAIN_PROFILE" \
        --wait
    xcrun stapler staple "$PKG_PATH"

    step "Verifying notarization..."
    spctl --assess -vv --type install "$PKG_PATH"
    echo; echo "[osx.sh +$(( $(date +%s) - t0 ))s] Build and notarization complete!"
else
    echo; echo "[osx.sh +$(( $(date +%s) - t0 ))s] Build complete (signed, not notarized)"
    echo "For a notarized installer: ./osx.sh notarize"
fi
echo "PKG: $PKG_PATH"
