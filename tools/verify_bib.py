"""Verify a LaTeX thebibliography against Crossref.

For each \bibitem, extract the quoted title, query Crossref for the closest
match, and report where the manuscript's authors / journal / volume / year
disagree with the registered record.

    python tools/verify_bib.py path/to/main.tex

Crossref is authoritative for anything with a DOI. Entries it cannot match
(arXiv preprints, some proceedings) are reported as UNMATCHED and need
checking by hand -- an unmatched entry is not evidence that the entry is wrong.
"""
import json
import re
import sys
import time
import urllib.parse
import urllib.request

MAILTO = "rebin.saleh@edu.bme.hu"  # Crossref polite pool


def clean(s):
    s = re.sub(r"\\emph\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\[a-zA-Z]+\s*", " ", s)
    s = s.replace("~", " ").replace("---", "-").replace("--", "-")
    s = re.sub(r"[{}\\]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def parse_bib(tex):
    start = tex.index(r"\begin{thebibliography}")
    end = tex.index(r"\end{thebibliography}")
    body = tex[start:end]
    out = []
    for m in re.finditer(r"\\bibitem\{([^}]+)\}(.*?)(?=\\bibitem\{|\Z)", body, re.S):
        key, raw = m.group(1), m.group(2)
        t = re.search(r"``(.+?)''", raw, re.S)
        title = clean(t.group(1)) if t else ""
        out.append((key, title, clean(raw)))
    return out


def crossref(title):
    q = urllib.parse.urlencode({
        "query.bibliographic": title, "rows": "1",
        "select": "title,author,container-title,volume,page,article-number,issued,DOI",
        "mailto": MAILTO})
    req = urllib.request.Request(
        "https://api.crossref.org/works?" + q,
        headers={"User-Agent": f"bib-verify/1.0 (mailto:{MAILTO})"})
    with urllib.request.urlopen(req, timeout=30) as r:
        items = json.load(r)["message"]["items"]
    return items[0] if items else None


def norm(s):
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def main(path):
    tex = open(path, encoding="utf8").read()
    entries = parse_bib(tex)
    print(f"# Bibliography verification: {path}")
    print(f"# {len(entries)} entries checked against Crossref\n")
    problems = 0
    for key, title, raw in entries:
        if not title:
            print(f"[{key}] NO TITLE PARSED\n")
            continue
        try:
            rec = crossref(title)
        except Exception as exc:
            print(f"[{key}] query failed: {exc}\n")
            continue
        time.sleep(0.4)
        if not rec:
            print(f"[{key}] UNMATCHED -- verify by hand\n    {title[:90]}\n")
            continue
        rt = (rec.get("title") or [""])[0]
        if norm(rt)[:45] != norm(title)[:45]:
            print(f"[{key}] UNMATCHED (nearest: {rt[:70]})\n    ours: {title[:70]}\n")
            continue

        authors = rec.get("author", [])
        first = authors[0] if authors else {}
        fam = first.get("family", "")
        journal = (rec.get("container-title") or [""])[0]
        vol = rec.get("volume") or ""
        art = rec.get("article-number") or rec.get("page") or ""
        yr = str((rec.get("issued", {}).get("date-parts") or [[""]])[0][0])

        # Journals are cited in abbreviated form (IEEE style), so a literal
        # comparison against Crossref's full title is meaningless. Accept the
        # venue if enough of its distinctive words survive abbreviation --
        # matched on 4-character prefixes, ignoring stopwords.
        STOP = {"the", "of", "on", "and", "for", "in", "a", "an", "ieee", "acm",
                "proceedings", "proc", "international", "int", "conference",
                "conf", "journal", "transactions", "trans"}
        jwords = [w for w in re.findall(r"[a-z]+", (journal or "").lower())
                  if w not in STOP and len(w) > 3]
        rawn = norm(raw)
        hits = sum(1 for w in jwords if w[:4] in rawn)
        journal_ok = (not jwords) or hits >= max(1, len(jwords) // 2)

        flags = []
        if fam and norm(fam) not in norm(raw):
            flags.append(f"first author '{fam}' not in entry")
        if not journal_ok:
            flags.append(f"journal '{journal}'")
        if vol and f"vol. {vol}" not in raw.replace("vol.~", "vol. "):
            flags.append(f"volume {vol}")
        if yr and yr not in raw:
            flags.append(f"year {yr}")
        if art and norm(art) not in norm(raw):
            flags.append(f"article/pages {art}")

        if flags:
            problems += 1
            print(f"[{key}] MISMATCH")
            print(f"    ours    : {raw[:150]}")
            print(f"    crossref: {'; '.join((a.get('given','')+' '+a.get('family','')).strip() for a in authors[:4])}"
                  f"{' et al.' if len(authors) > 4 else ''}")
            print(f"              {journal}, vol. {vol}, {art}, {yr}. doi:{rec.get('DOI')}")
            print(f"    differs : {', '.join(flags)}\n")
    print(f"\n# {problems} entries with mismatches")


if __name__ == "__main__":
    main(sys.argv[1])
