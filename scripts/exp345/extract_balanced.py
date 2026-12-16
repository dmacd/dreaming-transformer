"""Recover only dated source versions, before sampling any token windows."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import json
from pathlib import Path
import re
from xml.etree import ElementTree
import zipfile

from collect_balanced import ARCHIVES, DAYS, ROOT
from corpus import dates, docs, document, sha, write_rows

EXTRACTED = ROOT / "extracted"
WANTED = frozenset(DAYS)


def receipt(archive):
    return json.loads(archive.with_suffix(archive.suffix + ".json").read_text())


def stack(archive):
    """Join original Markdown to thread and attribution metadata. Discard all later revisions."""
    import libarchive

    host = archive.stem
    posts, initial = {}, {}
    checksum = receipt(archive)["sha256"]
    with libarchive.file_reader(str(archive)) as stream:
        found = set()
        for member in stream:
            name = Path(member.pathname).name
            if name not in {"Posts.xml", "PostHistory.xml"}:
                continue
            history = name == "PostHistory.xml"
            tail = b""
            for block in member.get_blocks(2**20):
                lines = (tail + block).split(b"\n")
                tail = lines.pop()
                for line in lines:
                    if b'CreationDate="2024-0' not in line and b'CreationDate="2023-12-' not in line:
                        continue
                    if history and b'PostHistoryTypeId="2"' not in line:
                        continue
                    row = ElementTree.fromstring(line.strip()).attrib
                    if row["CreationDate"][:10] not in WANTED:
                        continue
                    if history:
                        if len(row.get("Text", "")) >= 140:
                            initial[row["PostId"]] = row
                    elif row.get("ContentLicense") == "CC BY-SA 4.0" and row["PostTypeId"] in ("1", "2"):
                        posts[row["Id"]] = (row.get("ParentId", row["Id"]), row["CreationDate"][:10],
                                            row.get("OwnerUserId", row.get("OwnerDisplayName", "anonymous")))
            found.add(name)
            if len(found) == 2:
                break
    for key, row in initial.items():
        if key not in posts:
            continue
        thread, day, author = posts[key]
        if row["CreationDate"][:10] != day:
            continue
        url = f"https://{host}/posts/{key}/revisions"
        yield document(f"{host}/{key}", f"{host}/{thread}", day, row["Text"], "CC-BY-SA-4.0",
                       provider="Stack Exchange", host=host, author=author, url=url,
                       published=row["CreationDate"], initial_body=row["RevisionGUID"],
                       archive_sha256=checksum)


def wiki(archive):
    """Use raw source for the dated revision. Never transclude live templates or rendered HTML."""
    import mwparserfromhell
    import pyarrow.parquet as pq

    checksum = receipt(archive)["sha256"]
    columns = ["page_id", "title", "version", "date_modified", "wikitext"]
    for batch in pq.ParquetFile(archive).iter_batches(batch_size=2048, columns=columns):
        for index, timestamp in enumerate(batch.column("date_modified").to_pylist()):
            if not timestamp or timestamp[:10] not in WANTED:
                continue
            row = batch.slice(index, 1).to_pylist()[0]
            raw = row["wikitext"]
            if not raw or not row["version"] or len(raw) < 500:
                continue
            body = re.split(r"(?im)^==\s*(?:references|notes|see also|external links|sources)\s*==", raw)[0]
            body = re.sub(r"(?is)<ref\b[^>]*?/\s*>|<ref\b[^>]*?>.*?</ref\s*>|\{\|.*?\|\}", "", body)
            body = re.sub(r"(?i)\[\[(?:file|image|category):[^\n]+", "", body)
            cleaned = mwparserfromhell.parse(body).strip_code(keep_template_params=False).strip()
            if len(cleaned) < 360:
                continue
            version = str(row["version"])
            yield document("enwiki/" + version, f"enwiki/{row['page_id']}", timestamp[:10],
                           row["title"] + "\n" + cleaned, "CC-BY-SA-4.0",
                           provider="English Wikipedia", title=row["title"], modified=timestamp,
                           version=version, url="https://en.wikipedia.org/w/index.php?oldid=" + version,
                           archive_sha256=checksum, wikitext_sha256=sha(raw.encode()))


def extract(path):
    directory = EXTRACTED / path.name
    done = directory / "counts.json"
    if done.exists():
        return json.loads(done.read_text())
    groups = defaultdict(list)
    reader = stack if path.suffix == ".7z" else wiki
    for row in reader(path):
        groups[row["date"]].append(row)
    if not groups:
        raise ValueError(f"No dated documents in {path}")
    for date, rows in groups.items():
        write_rows(directory / f"{date}.jsonl.gz", rows)
    counts = {day: len(groups[day]) for day in DAYS}
    done.write_text(json.dumps(counts, sort_keys=True))
    return counts


def weather(day):
    """Keep one dated bulletin per office to reduce overlap between same-day updates."""
    path = ARCHIVES / "weather" / f"{day}.zip"
    meta = receipt(path)
    offices = set()
    with zipfile.ZipFile(path) as archive:
        for name in sorted(archive.namelist(), key=lambda n: sha(n.encode())):
            match = re.fullmatch(r"(AFD\w{3})_(\d{12})\.txt", Path(name).name)
            if not match:
                continue
            office, stamp = match.groups()
            issued = datetime.strptime(stamp, "%Y%m%d%H%M")
            if office in offices or issued.date().isoformat() != day:
                continue
            raw = archive.read(name)
            text = raw.decode("utf-8", "replace").replace("\r", "")
            text = re.split(r"(?im)^\.?(?:AVIATION|MARINE|\w{3} WATCHES/WARNINGS/ADVISORIES)\b|^\$\$", text)[0]
            lines = [s.strip() for s in text.splitlines() if s.strip() and not s.startswith("&&")]
            loc = next((i for i, s in enumerate(lines) if "national weather service" in s.lower()), None)
            if loc is None:
                continue
            text = "\n".join(lines[loc:loc+2]) + "\n" + " ".join(lines[loc+2:])
            if len(text) < 900:
                continue
            offices.add(office)
            yield document(f"NWS/{name}", "NWS/" + office, day, text, "US-PD",
                           provider="NWS", published=issued.isoformat() + "Z", modified=issued.isoformat() + "Z",
                           office=office, url=meta["url"], member=name, archive_sha256=meta["sha256"],
                           bulletin_sha256=sha(raw))


def combine(day):
    import gzip
    raw = ROOT / "raw/by-date"
    for source, suffix in [("reference", ".parquet"), ("news", None), ("science", ".7z")]:
        target = raw / source / f"{day}.jsonl.gz"
        if target.exists():
            continue
        rows = list(docs(source, day)) if source != "reference" else []
        if suffix:
            for p in sorted(EXTRACTED.glob("*" + suffix + f"/{day}.jsonl.gz")):
                with gzip.open(p, "rt") as f:
                    rows.extend(map(json.loads, f))
        else:
            rows.extend(weather(day))
        if len({doc["id"] for doc in rows}) != len(rows):
            raise ValueError(f"Duplicate document in {source}/{day}")
        write_rows(target, rows)


if __name__ == "__main__":
    import sys
    if sys.argv[1] == "extract":
        with ProcessPoolExecutor(20) as pool:
            jobs = {pool.submit(extract, p): p for p in ARCHIVES.glob("*") if p.suffix in (".7z", ".parquet")}
            for job in as_completed(jobs):
                counts = job.result()
                print(jobs[job].name, sum(counts.values()), "min", min(counts.values()), flush=True)
    else:
        with ProcessPoolExecutor(10) as pool:
            list(pool.map(combine, dates(sys.argv[1])))
