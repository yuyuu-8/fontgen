#!/bin/sh
# Публикация веб-демо на GitHub Pages: экспорт ONNX и данных → сборка → ветка gh-pages.
# Использование: scripts/deploy_web.sh [путь к чекпойнту генератора]
set -e
cd "$(dirname "$0")/.."
ROOT=$(pwd)
.venv/bin/python -m fontgen.export_web ${1:+--model "$1"}
(cd web && BASE=/fontgen/ npm run build)
touch web/dist/.nojekyll
TMP=$(mktemp -d)
cp -R web/dist/. "$TMP"
cd "$TMP"
git init -q -b gh-pages
git add -A
git -c user.name="fontgen" -c user.email="fontgen@localhost" commit -qm "Веб-демо: сборка $(date '+%Y-%m-%d %H:%M')"
git push -q --force "$(cd "$ROOT" && git remote get-url origin)" gh-pages
rm -rf "$TMP"
echo "опубликовано: https://yuyuu-8.github.io/fontgen/"
