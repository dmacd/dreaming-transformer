"""Stage versioned supplementary texts for the balanced December and January–June streams."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time
import zipfile

from corpus import dates, PERIODS


ROOT = Path("/data/dreaming-gpt2-exp345/balanced")
ARCHIVES = ROOT / "archives"
INVENTORY = Path(__file__).with_name("dated-sources.json")
DAYS = [d for period in PERIODS for d in dates(period)]


def weather_url(day):
    """Use the exclusive UTC end of the IEM product archive query."""
    end = date.fromisoformat(day) + timedelta(days=1)
    return ("https://mesonet.agron.iastate.edu/cgi-bin/afos/retrieve.py?pil=AFD&fmt=zip"
            f"&sdate={day}T00:00Z&edate={end}T00:00Z&limit=9999")


def file_hash(path):
    digest = sha256()
    with path.open("rb") as reader:
        for part in iter(lambda: reader.read(2**20), b""):
            digest.update(part)
    return digest.hexdigest()


def download(entry):
    """Check each completed artifact against its pinned digest or a first-access receipt."""
    target = ARCHIVES / entry["name"]
    target.parent.mkdir(parents=True, exist_ok=True)
    receipt = target.with_suffix(target.suffix + ".json")
    if receipt.exists():
        prior = json.loads(receipt.read_text())
        if (prior["url"] != entry["url"] or prior["sha256"] != entry.get("sha256", prior["sha256"])
                or file_hash(target) != prior["sha256"]):
            raise ValueError(f"Frozen archive changed: {target}")
        return target
    partial = target.with_suffix(target.suffix + ".part")
    for attempt in range(4):
        result = subprocess.run([
            "curl", "--location", "--fail", "--silent", "--show-error", "--connect-timeout", "25",
            "--speed-time", "60", "--speed-limit", "4096", "--user-agent", "DreamingTransformerResearch/1.0",
            "--output", str(partial), entry["url"],
        ])
        if result.returncode == 0:
            actual = file_hash(partial)
            if "sha256" in entry:
                valid = actual == entry["sha256"] and partial.stat().st_size == entry["size"]
            else:
                valid = False
                if zipfile.is_zipfile(partial):
                    with zipfile.ZipFile(partial) as z:
                        valid = 100 <= len(z.filelist) < 9999 and z.testzip() is None
            if valid:
                partial.replace(target)
                receipt.write_text(json.dumps(dict(entry, size=target.stat().st_size, sha256=actual), indent=2) + "\n")
                return target
        time.sleep(2 ** attempt)
    raise ValueError(f"Incomplete or changed source {entry['name']}")


def collect():
    """Limit requests per host and keep going independently when a download needs a retry."""
    resources = json.loads(INVENTORY.read_text())
    weather = [{"name": f"weather/{d}.zip", "url": weather_url(d)} for d in DAYS]
    resources.sort(key=lambda r: (r["name"] not in ("000_00000.parquet", "math.stackexchange.com.7z"),
                                  r["size"]))
    errors = []
    with ThreadPoolExecutor(4) as data_pool, ThreadPoolExecutor(2) as weather_pool:
        jobs = {pool.submit(download, item): item["name"]
                for pool, items in ((data_pool, resources), (weather_pool, weather)) for item in items}
        start = time.monotonic()
        for n, job in enumerate(as_completed(jobs), 1):
            try:
                job.result()
            except Exception as exc:
                errors.append(jobs[job])
                print(f"Failed {jobs[job]}: {exc}", flush=True)
            eta = (time.monotonic() - start) * (len(jobs) - n) / n / 60
            print(f"Collected {n}/{len(jobs)} {jobs[job]}, ETA {eta:.1f} min", flush=True)
    if errors:
        raise RuntimeError(f"Pending downloads: {errors}")


if __name__ == "__main__":
    collect()
