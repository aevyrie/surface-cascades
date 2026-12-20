#!/usr/bin/env bash
# Assemble the project site for GitHub Pages and, with --push, publish it to the gh-pages branch, which Pages serves
# as is (Settings > Pages > Deploy from a branch: gh-pages, / (root)); no Actions run.
# The report (report/) is the site's root page and the WebGPU demo is under demo/.
#   tools/publish-pages.sh                  assemble in target/pages, the demo from origin's web-dist branch
#   tools/publish-pages.sh --demo dist      the demo from a staged site (./web/dist.sh writes dist/)
#   tools/publish-pages.sh --push           assemble, then force-push the site to origin's gh-pages
#   --out <dir>                             assemble there instead of target/pages
# The report's media/ and data.json come from report/build.py (it needs the GPU) and are not committed, so they must
# be present. gh-pages holds one commit, the site as assembled: each push replaces it whole.
set -euo pipefail
cd "$(dirname "$0")/.."

demo=web-dist
out=target/pages
push=0
while (($#)); do
  case "$1" in
    --demo) demo=$2; shift 2 ;;
    --out) out=$2; shift 2 ;;
    --push) push=1; shift ;;
    -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

for f in report/index.html report/data.json report/media/rc-cove.jpg; do
  [[ -e $f ]] || { echo "missing $f: python3 report/build.py makes the report's media and data" >&2; exit 1; }
done

rm -rf "$out"
mkdir -p "$out/demo"
cp report/index.html report/*.js report/data.json "$out/"
cp -R report/figs report/media "$out/"

if [[ $demo == web-dist ]]; then
  git fetch -q origin web-dist
  demo_rev="web-dist $(git rev-parse --short origin/web-dist)"
  git archive origin/web-dist | tar -x -C "$out/demo"
else
  [[ -f $demo/index.html && -d $demo/pkg ]] || { echo "$demo is not a staged site (index.html, pkg/)" >&2; exit 1; }
  demo_rev=$demo
  cp -R "$demo"/. "$out/demo/"
fi
# Netlify's settings mean nothing to Pages
rm -f "$out/demo/netlify.toml" "$out/demo/.nojekyll"
# the demo must read its scenes from its own folder, not from the site's root
grep -q 'data-asset-base="\."' "$out/demo/index.html" \
  || { echo "$demo_rev: the demo's index.html has no data-asset-base=\".\" (web/index.html), so it can't run under demo/" >&2; exit 1; }
find "$out" -name .DS_Store -delete
touch "$out/.nojekyll"
echo "assembled $out ($(du -sh "$out" | cut -f1)): report $(git rev-parse --short HEAD), demo $demo_rev"

if ((push)); then
  git_dir=$(git rev-parse --absolute-git-dir)
  index=$(mktemp -d)/index
  site=$(cd "$out" && pwd)
  GIT_DIR=$git_dir GIT_WORK_TREE=$site GIT_INDEX_FILE=$index git -C "$site" add -A --force .
  tree=$(GIT_DIR=$git_dir GIT_INDEX_FILE=$index git write-tree)
  rm -rf "$(dirname "$index")"
  commit=$(git commit-tree "$tree" -m "Site: report $(git rev-parse --short HEAD), demo $demo_rev")
  git push -f origin "$commit:refs/heads/gh-pages"
  echo "pushed $commit to gh-pages"
fi
