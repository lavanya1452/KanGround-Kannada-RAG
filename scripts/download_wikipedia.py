# -*- coding: utf-8 -*-
"""(Re)download the 10 Kannada Wikipedia articles used by KanGround-QA.

The repository already ships the exact extracts used in the paper (data/raw/*.json,
CC BY-SA 4.0).  This script is only needed to regenerate them.  Wikipedia pages change;
the script warns when the current revision differs from the one used in the paper, in
which case anchors may no longer match and build_dataset.py will report them.

Usage:  python scripts/download_wikipedia.py [--force]
"""
import json, os, sys, time, urllib.parse, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
API = "https://kn.wikipedia.org/w/api.php"
# title -> (pageid, revision id used in the paper)
ARTICLES = {
    "ಹಂಪೆ": (936, 1377303), "ಬಾದಾಮಿ": (1828, 1441864), "ಐಹೊಳೆ": (1894, 1372600),
    "ಬೇಲೂರು": (1908, 1375539), "ಹಳೇಬೀಡು": (8770, 1369026), "ಶ್ರವಣಬೆಳಗೊಳ": (2385, 1371163),
    "ಗೋಲ ಗುಮ್ಮಟ": (17062, 1439507), "ಮೈಸೂರು ಅರಮನೆ": (1696, 1360197),
    "ಶ್ರೀರಂಗಪಟ್ಟಣ": (9705, 1365575), "ಚಿತ್ರದುರ್ಗ ಕೋಟೆ": (82602, 1346560),
}
UA = "KanGround-QA/1.0 (research dataset builder; contact: see README)"


def fetch(title):
    params = dict(action="query", prop="extracts|info", inprop="url", explaintext=1,
                  redirects=1, format="json", titles=title)
    req = urllib.request.Request(API + "?" + urllib.parse.urlencode(params), headers={"User-Agent": UA})
    data = json.loads(urllib.request.urlopen(req, timeout=60).read().decode("utf-8"))
    return next(iter(data["query"]["pages"].values()))


def main(force=False):
    os.makedirs(RAW, exist_ok=True)
    for title, (pid, rev) in ARTICLES.items():
        out = os.path.join(RAW, f"{pid}.json")
        if os.path.exists(out) and not force:
            continue
        page = fetch(title)
        if page.get("lastrevid") != rev:
            print(f"WARNING {title}: current revision {page.get('lastrevid')} != paper revision {rev}")
        json.dump(page, open(out, "w", encoding="utf-8"), ensure_ascii=False)
        print("saved", title, len(page.get("extract", "")), "chars")
        time.sleep(1.0)


if __name__ == "__main__":
    main(force="--force" in sys.argv)
