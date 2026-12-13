"""Collect dated, licensed source versions for the two frozen 355M streams."""

import csv
import datetime as dt
import gzip
import hashlib
import html
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import tarfile
import time
import unicodedata
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


RAW = Path("/data/dreaming-gpt2-exp345/inputs/raw")
PERIODS = {"pilot": ("2023-12-01", 14), "dated": ("2024-01-01", 180)}
SOURCES = ("news", "science", "code")


def dates(period):
    start, length = PERIODS[period]
    return [(dt.date.fromisoformat(start) + dt.timedelta(days=i)).isoformat() for i in range(length)]


def sha(content):
    return hashlib.sha256(content).hexdigest()


def fetch(url, limit=32 << 20):
    """Read a bounded public response, retrying transient service failures."""
    req = Request(
        url,
        headers={
            "User-Agent": "DreamingTransformerResearch/1.0 (continual-learning study)",
            "Accept-Encoding": "gzip",
        },
    )
    for attempt in range(6):
        try:
            with urlopen(req, timeout=45) as response:
                data = response.read(limit + 1)
                if len(data) > limit:
                    raise ValueError("Response exceeds collection limit")
                return gzip.decompress(data) if response.headers.get("Content-Encoding") == "gzip" else data
        except (TimeoutError, URLError, ConnectionError) as error:
            if isinstance(error, HTTPError) and error.code not in (403, 408, 429, 500, 502, 503, 504):
                raise
            if attempt == 5:
                raise
            time.sleep(min(32, 2**attempt))


def path_for(source, date):
    return RAW / "by-date" / source / f"{date}.jsonl.gz"


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False, sort_keys=True).encode() + b"\n")
    tmp.replace(path)


def docs(source, date):
    with gzip.open(path_for(source, date), "rt") as file:
        yield from map(json.loads, file)


def document(key, family, date, text, license_id, **evidence):
    return {
        "id": key,
        "family": family,
        "date": date,
        "text": text,
        "sha256": sha(text.encode()),
        "license": license_id,
        "evidence": evidence,
    }


def news():
    """Read the MOT release once and reject articles whose reported text changed after publication day."""
    wanted = {d: [] for period in PERIODS for d in dates(period)}
    if all(path_for("news", d).exists() for d in wanted):
        return
    with tarfile.open(RAW / "eng_voanews.tgz", "r|gz") as archive:
        for member in archive:
            if not member.isfile() or "/article/" not in member.name:
                continue
            row = json.load(archive.extractfile(member))
            published = row.get("time_published") or ""
            date = published[:10]
            modified = row.get("time_modified") or ""
            if date not in wanted or modified[:10] > date or row.get("predicted_language") != "eng":
                continue
            authors = row.get("authors") or []
            if any(
                re.search(r"Reuters|Associated Press|Agence France.Presse|^AFP$|^AP$", a, re.I)
                for a in authors
            ):
                continue
            text = "\n\n".join([row["title"], *row["paragraphs"]]).strip()
            if text:
                wanted[date].append(
                    document(
                        row["url"],
                        row["url"],
                        date,
                        text,
                        "Public-Domain",
                        collection_license="CC-BY-4.0",
                        authors=authors,
                        published=published,
                        modified=modified,
                        member=member.name,
                        release="MOT-v1.11",
                    )
                )
    for date, rows in wanted.items():
        write_rows(path_for("news", date), sorted(rows, key=lambda r: r["id"]))


def plain(text):
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", text)).split())


def normalized(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def science(date):
    """Match Europe PMC abstracts against their licensed, dated first-version deposit."""
    candidates = {}
    for server in ("biorxiv", "medrxiv"):
        cursor = 0
        while True:
            url = f"https://api.biorxiv.org/details/{server}/{date}/{date}/{cursor}/json"
            result = json.loads(fetch(url))
            rows = result.get("collection", [])
            for row in rows:
                if str(row["version"]) == "1" and row["date"] == date and row["license"] in ("cc_by", "cc0"):
                    candidates[row["doi"].lower()] = (row, server)
            cursor += len(rows)
            if not rows or cursor >= int(result["messages"][0].get("total", 0)):
                break
    found = {}
    keys = sorted(candidates)
    for start in range(0, len(keys), 20):
        query = "SRC:PPR AND (" + " OR ".join(f'DOI:"{doi}"' for doi in keys[start : start + 20]) + ")"
        url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urlencode(
            {"query": query, "pageSize": 100, "resultType": "core", "format": "json"}
        )
        for row in json.loads(fetch(url))["resultList"]["result"]:
            doi = (row.get("doi") or "").lower()
            if doi not in candidates or row.get("firstPublicationDate") != date:
                continue
            first, server = candidates[doi]
            abstract = plain(row.get("abstractText") or "")
            if not abstract or normalized(abstract) != normalized(plain(first["abstract"])):
                continue
            found[doi] = document(
                doi + "v1",
                doi,
                date,
                abstract,
                "CC-BY" if first["license"] == "cc_by" else "CC0",
                europe_pmc=row["id"],
                doi=doi,
                server=server,
                version=1,
                first_version_abstract_sha256=sha(first["abstract"].encode()),
            )
    return [found[key] for key in sorted(found)]


def release_index():
    """Read registry metadata once and freeze eligible releases indexed by UTC upload date."""
    target = RAW / "release-index.json"
    if target.exists():
        return json.loads(target.read_text())
    wanted = {d: [] for period in PERIODS for d in dates(period)}
    names = {}
    csv.field_size_limit(32 << 20)
    with tarfile.open(RAW / "db-dump.tar.gz", "r|gz") as archive:
        for member in archive:
            name = PurePosixPath(member.name).name
            if name not in ("crates.csv", "versions.csv"):
                continue
            reader = csv.DictReader(line.decode("utf-8") for line in archive.extractfile(member))
            print(f"Reading {name} with columns {reader.fieldnames}", flush=True)
            for row in reader:
                date = row["created_at"][:10]
                if name == "crates.csv":
                    if date >= "2019-06-01":
                        names[row["id"]] = row["name"]
                elif date in wanted and row["yanked"] in ("f", "false", "0"):
                    terms = set(re.split(r"\s+OR\s+|[/|]", (row.get("license") or "").strip("() ")))
                    license_id = next((term for term in ("MIT", "Apache-2.0") if term in terms), None)
                    if license_id:
                        wanted[date].append(
                            {
                                "crate_id": row["crate_id"],
                                "version": row["num"],
                                "date": date,
                                "license": license_id,
                                "sha256": row.get("checksum"),
                                "uploaded": row["created_at"],
                            }
                        )
    for date, rows in wanted.items():
        selected = [{**row, "name": names[row["crate_id"]]} for row in rows if row["crate_id"] in names]
        wanted[date] = sorted(selected, key=lambda r: sha((r["name"] + "@" + r["version"]).encode()))
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(wanted, separators=(",", ":")))
    tmp.replace(target)
    return wanted


def code(date, index, *, existing=(), min_chars=2_800_000, min_families=24):
    """Collect immutable crate sources as text, verifying the registry digest before reading Rust files."""
    rows = list(existing)
    total = sum(len(r["text"]) for r in rows)
    collected = {r["evidence"]["url"] for r in rows}
    families = {r["family"] for r in rows}
    for item in index[date]:
        name, version = item["name"], item["version"]
        url = f"https://static.crates.io/crates/{name}/{name}-{version}.crate"
        if url in collected:
            continue
        try:
            blob = fetch(url, 8 << 20)
        except HTTPError as error:
            if error.code == 404:
                continue
            raise
        except ValueError:
            continue
        expected = item["sha256"]
        if not expected:
            lower = name.lower()
            prefix = (
                "1/"
                if len(lower) == 1
                else "2/"
                if len(lower) == 2
                else f"3/{lower[0]}/"
                if len(lower) == 3
                else f"{lower[:2]}/{lower[2:4]}/"
            )
            entries = map(json.loads, fetch("https://index.crates.io/" + prefix + lower).splitlines())
            expected = next(e["cksum"] for e in entries if e["vers"] == version)
        expected = expected.removeprefix("\\x")
        if sha(blob) != expected:
            raise ValueError(f"Registry digest mismatch for {name} {version}")
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as archive:
            for member in archive:
                parts = PurePosixPath(member.name).parts
                if (
                    not member.isfile()
                    or len(parts) < 3
                    or parts[1] != "src"
                    or not member.name.endswith(".rs")
                    or member.size > 256_000
                ):
                    continue
                if any(p in ("vendor", "vendored", "generated", "third_party") for p in parts):
                    continue
                text = archive.extractfile(member).read().decode(errors="replace")
                if not text.strip() or re.search(
                    r"(?im)^\s*(?://|/\*)\s*(?:@generated|automatically generated)", text
                ):
                    continue
                header = re.findall(r"SPDX-License-Identifier:\s*([^\r\n*]+)", text[:3000])
                if header and not all(
                    item["license"] in re.split(r"\s+OR\s+|[/|]", h.strip("() ")) for h in header
                ):
                    continue
                identity = f"{name}@{version}/" + "/".join(parts[1:])
                rows.append(
                    document(
                        identity,
                        name,
                        date,
                        text,
                        item["license"],
                        url=url,
                        archive_sha256=expected,
                        uploaded=item["uploaded"],
                        member=member.name,
                    )
                )
                total += len(text)
                families.add(name)
        if total >= min_chars and len(families) >= min_families:
            break
    return rows


def expand_short_dates():
    """Collect further releases only on dates still short after scanning the complete local pool."""
    root = RAW.parent
    official = root / "dated"
    if (official / "stream.json").exists():
        raise ValueError("The official source stream is already frozen")
    short = official / "source-shortfalls.json"
    dates_needed = sorted({entry["date"] for entry in json.loads(short.read_text())})
    if not set(dates_needed).issubset(dates("dated")):
        raise ValueError("A shortfall falls outside the official calendar")
    batch = sha(short.read_bytes())
    index = release_index()

    def expand(date):
        archive = RAW / "pool-history" / batch / date
        archive.mkdir(parents=True, exist_ok=True)
        if (archive / "receipt.json").exists():
            return date, "already expanded"
        source = path_for("code", date)
        old = list(docs("code", date))
        count = sum(len(r["text"]) for r in old)
        families = len({r["family"] for r in old})
        extended = code(date, index, existing=old, min_chars=count + 4_000_000, min_families=families + 48)
        if len(extended) == len(old):
            raise ValueError(f"Exhausted selected registry releases on {date}")
        shutil.copyfile(source, archive / "raw-code.jsonl.gz")
        for cache in ("candidates", "complete-candidates"):
            cached = root / cache / "code" / (date + ".jsonl.gz")
            if cached.exists():
                cached.replace(archive / (cache + ".jsonl.gz"))
        write_rows(source, extended)
        receipt = {
            "date": date,
            "previous_documents": len(old),
            "documents": len(extended),
            "previous_sha256": sha((archive / "raw-code.jsonl.gz").read_bytes()),
            "sha256": sha(source.read_bytes()),
        }
        (archive / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        return date, f"{len(old)} to {len(extended)} documents"

    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for n, (date, message) in enumerate(pool.map(expand, dates_needed), 1):
            eta = (time.monotonic() - start) * (len(dates_needed) - n) / n / 60
            print(f"Expanded {date}: {message} [{n}/{len(dates_needed)}, ETA {eta:.1f} min]", flush=True)


def collect(source):
    if source == "expand-code":
        expand_short_dates()
        return
    if source == "news":
        news()
        return
    index = release_index() if source == "code" else {}
    days = [d for period in PERIODS for d in dates(period) if not path_for(source, d).exists()]
    start = time.monotonic()

    def one(date):
        rows = code(date, index) if source == "code" else science(date)
        write_rows(path_for(source, date), rows)
        return date, len(rows)

    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, (date, n) in enumerate(pool.map(one, days), 1):
            print(
                f"{source} {date} {n} documents [{i}/{len(days)}], ETA {(time.monotonic() - start) * (len(days) - i) / i / 60:.1f} min",
                flush=True,
            )


if __name__ == "__main__":
    collect(sys.argv[1])
