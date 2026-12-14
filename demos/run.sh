#!/bin/bash
# Build and run the demos.
#   ./run.sh                 all of them
#   ./run.sh flask shop      only these (cli, accelerator, flask, django, fastapi, shop, paper)
#
# The first run makes a virtual environment in demos/.venv with the web
# frameworks and Party (from this repository) in it. Binaries go to demos/build.
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
VENV="$HERE/.venv"
OUT="$HERE/build"

if [ ! -x "$VENV/bin/party" ]; then
    echo "== setting up demos/.venv (once) =="
    python3 -m venv "$VENV"
    "$VENV/bin/pip" install --quiet -r "$HERE/requirements.txt" -e "$ROOT"
fi
mkdir -p "$OUT"
party="$VENV/bin/party"
demos="${*:-cli accelerator flask django fastapi shop paper}"

for demo in $demos; do
    echo
    echo "== $demo =="
    case "$demo" in
    cli)            # compiled entirely to assembly: the binary needs no Python
        "$party" --strict "$HERE/cli/wordfreq.py" -o "$OUT/wordfreq"
        "$OUT/wordfreq" "$ROOT/README.md" 8 ;;
    accelerator)    # an ordinary Python program calling compiled functions
        "$VENV/bin/python" "$HERE/accelerator/use_it.py" ;;
    flask|django|fastapi)   # a web app as one binary; its computing functions are compiled
        "$party" --hybrid "$HERE/$demo/app.py" -o "$OUT/$demo-demo"
        "$OUT/$demo-demo" 2>&1 | grep -v -i "deprecat\|noqa" ;;
    shop)           # FastAPI + SQLite, analytics compiled through party.accel
        "$party" --hybrid "$HERE/shop/service.py" -o "$OUT/shop"
        rm -f "$OUT/shop.db"
        SHOP_DB="$OUT/shop.db" "$OUT/shop" 2>&1 | grep -v -i "deprecat\|noqa" ;;
    paper)          # a research paper's experiment, compiled entirely to assembly
        "$party" --strict "$HERE/artem-paper/vmg.py" -o "$OUT/vmg"
        "$OUT/vmg" retrain rule ;;
    *)
        echo "unknown demo: $demo (cli, accelerator, flask, django, fastapi, shop, paper)" >&2
        exit 2 ;;
    esac
done
