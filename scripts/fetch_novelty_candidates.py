"""Fetch and archive the source documents for the four novelty probes."""

import argparse
import gzip
from hashlib import sha256
from html import unescape
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re
import tarfile
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


JULIA_REVISION = "5fe89b8ddc166260bfcd4a195b305aff0ccad686"
WIKI_NEWEST = "2026-11-19T22:39:00Z"
WIKI_OLDEST = "2026-10-26T00:00:00Z"
PM_QUERY = "SRC:MED AND HAS_ABSTRACT:Y AND OPEN_ACCESS:Y AND FIRST_PDATE:[2025-06-01 TO 2025-06-30]"
USER_AGENT = "DreamingTransformers/0.1 (academic reproducibility)"
TARGET_CHARACTERS = 1_350_000


def fetch(url: str, **params) -> bytes:
    if params:
        url += "?" + urlencode(params)
    request = Request(url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"})
    for attempt in range(5):
        try:
            with urlopen(request, timeout=35) as response:
                content = response.read()
                return gzip.decompress(content) if response.headers.get("Content-Encoding") == "gzip" else content
        except HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == 4:
                raise
            retry_after = error.headers.get("Retry-After", "")
            delay = int(retry_after) if retry_after.isdigit() else (60 * (attempt + 1) if error.code == 429 else 2 ** attempt)
            print(f"{request.host} returned {error.code}; retrying after {delay}s", flush=True)
        except (URLError, TimeoutError):
            if attempt == 4:
                raise
            delay = 2 ** attempt
        sleep(delay)
    raise AssertionError("HTTP retry loop did not return")


def call_wiki(api: str, **params) -> dict:
    for attempt in range(5):
        sleep(13)
        result = json.loads(fetch(api, format="json", formatversion=2, maxlag=5, **params))
        if result.get("error", {}).get("code") != "maxlag":
            return result
        sleep(5 + attempt)
    raise RuntimeError("MediaWiki reported persistent replication lag")


def wiki_text(source: str) -> str:
    import mwparserfromhell

    code = mwparserfromhell.parse(source)
    for node in code.filter_tags():
        if str(node.tag).casefold() in {"ref", "references", "gallery", "math", "table", "timeline"} and code.contains(node):
            code.remove(node)
    for node in code.filter_wikilinks():
        prefix, separator, _ = str(node.title).partition(":")
        if separator and prefix.strip().casefold() in {"category", "catégorie", "categorie", "file", "image", "fichier", "bestand"}:
            if code.contains(node):
                code.remove(node)
    return "\n\n".join(" ".join(part.split()) for part in code.strip_code().split("\n\n") if part.strip())


def julia() -> dict:
    url = f"https://codeload.github.com/JuliaLang/julia/tar.gz/{JULIA_REVISION}"
    content = fetch(url)
    documents = []
    with tarfile.open(fileobj=BytesIO(content), mode="r:gz") as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            relative = path.parts[1:]
            if (
                not member.isfile() or len(relative) < 2 or relative[0] not in {"base", "stdlib", "test"}
                or path.suffix != ".jl" or member.size < 240
            ):
                continue
            text = archive.extractfile(member).read().decode("utf-8")
            documents.append({"id": "/".join(relative), "text": text})
    return {
        "source": {
            "repository": "JuliaLang/julia", "release": "v1.12.5", "revision": JULIA_REVISION,
            "archive": url, "archive_sha256": sha256(content).hexdigest(), "license": "MIT",
        },
        "documents": documents,
    }


def wiki(language: str, oldest=WIKI_OLDEST, newest=WIKI_NEWEST, characters_needed=TARGET_CHARACTERS) -> dict:
    """Collect stable first revisions from a bounded MediaWiki creation interval."""
    api = f"https://{language}.wikipedia.org/w/api.php"
    params = dict(
        action="query", list="recentchanges", rctype="new", rcnamespace=0, rclimit=500,
        rcprop="title|ids|timestamp|sizes|flags", rcstart=newest, rcend=oldest,
        rcshow="!redirect",
    )
    changes = {}
    for _ in range(20):
        result = call_wiki(api, **params)
        if "error" in result:
            raise RuntimeError(str(result["error"]))
        for row in result["query"]["recentchanges"]:
            if row["old_revid"] == 0 and row["revid"] and row.get("newlen", 0) >= 1400:
                changes[row["pageid"]] = row
        if len(changes) >= 2500 or "continue" not in result:
            break
        params.update(result["continue"])
    print(f"{language} indexed {len(changes):,} eligible creation revisions", flush=True)

    # Intermix creation dates before selecting enough article text.
    ordered = sorted(changes.values(), key=lambda row: sha256(str(row["revid"]).encode()).digest())
    documents = []
    characters = 0
    for start in range(0, min(len(ordered), 2200), 50):
        batch = ordered[start : start + 50]
        result = call_wiki(
            api, action="query", prop="revisions", revids="|".join(str(row["revid"]) for row in batch),
            rvprop="ids|content", rvslots="main",
        )
        if "error" in result:
            raise RuntimeError(str(result["error"]))
        contents = {
            revision["revid"]: revision.get("slots", {}).get("main", {}).get("content")
            for page in result.get("query", {}).get("pages", [])
            for revision in page.get("revisions", [])
        }
        for row in batch:
            markup = contents.get(row["revid"])
            if not markup:
                continue
            text = wiki_text(markup)
            if len(text) < 360:
                continue
            documents.append({
                "id": str(row["pageid"]), "revision": row["revid"], "first_revision_utc": row["timestamp"],
                "title": row["title"], "url": f"https://{language}.wikipedia.org/?oldid={row['revid']}",
                "text": text,
            })
            characters += len(text)
        print(f"{language} {len(documents)} articles and {characters:,} characters", flush=True)
        if characters >= characters_needed:
            break
    return {
        "source": {
            "api": api, "language": language, "first_revision_from_utc": oldest,
            "first_revision_to_utc": newest, "selection": "nonredirect mainspace creation revisions",
            "parser": f"mwparserfromhell {version('mwparserfromhell')}",
        },
        "documents": documents,
    }


def pubmed() -> dict:
    api = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
    cursor = "*"
    documents = []
    seen = set()
    characters = 0
    for _ in range(28):
        result = json.loads(fetch(api, query=PM_QUERY, resultType="core", pageSize=250, format="json", cursorMark=cursor))
        for row in result["resultList"]["result"]:
            pmid = row.get("pmid")
            date = row.get("firstPublicationDate", "")
            if (
                not pmid or pmid in seen or not row.get("pmcid") or row.get("isOpenAccess") != "Y"
                or not ("2025-06-01" <= date <= "2025-06-30")
                or (row.get("license") or "").lower() not in {"cc by", "cc0"}
            ):
                continue
            text = " ".join(unescape(re.sub(r"<[^>]+>", " ", row.get("abstractText") or "")).split())
            if len(text) < 400:
                continue
            seen.add(pmid)
            characters += len(text)
            documents.append({
                "id": pmid, "pmcid": row["pmcid"], "doi": row.get("doi"), "first_publication_date": date,
                "license": row["license"], "text": text,
            })
        following = result.get("nextCursorMark")
        if characters >= TARGET_CHARACTERS or not following or following == cursor:
            break
        cursor = following
    return {"source": {"api": api, "query": PM_QUERY, "licenses": ["cc by", "cc0"]}, "documents": documents}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--experiment1-dutch", action="store_true", help="collect the expanded 38-day study source")
    args = parser.parse_args()
    args.path.mkdir(parents=True, exist_ok=True)

    def collect(item) -> None:
        domain, source = item
        output = args.path / f"{domain}.json.gz"
        if output.is_file():
            print(f"{domain} source snapshot exists", flush=True)
            return
        result = source()
        count = len(result["documents"])
        if not count:
            raise RuntimeError(f"No eligible source documents for {domain}")
        staged = output.with_suffix(".pending")
        staged.write_bytes(gzip.compress(json.dumps(result, ensure_ascii=False).encode(), mtime=0))
        staged.replace(output)
        print(f"{domain} archived {count:,} documents in {output.name}", flush=True)

    if args.experiment1_dutch:
        collect(("dutch", lambda: wiki("nl", WIKI_OLDEST, "2026-11-23T23:59:59Z", 4_800_000)))
        return
    providers = {"code": julia, "dutch": lambda: wiki("nl"), "pubmed": pubmed, "french": lambda: wiki("fr")}
    for item in providers.items():
        collect(item)


if __name__ == "__main__":
    main()
