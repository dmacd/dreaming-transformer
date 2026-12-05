"""Retrieve only the released CITB files used in this experiment."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

from .files import CONFIG, RAW, ROOT, file_hash, read, save


WARM = "data/CIT_data/initial_multitask_learning/defintion_pos_2"
ARROW = "data-00000-of-00001.arrow"
UNSEEN = "data/CIT_data/official_test_data"
SPLITS = "data/splits/CIT_splits"


def order_path(horizon: int, order: int) -> str:
    stream = "cl_dialogue_tasks" if horizon == 19 else "cl_dialogue_long_tasks"
    return f"data/CIT_data/task_orders/stream={stream}/order{order}.txt"


def download(url: str, path: Path) -> None:
    """Atomically fetch a release file with bounded retries."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".fetch-", delete=False) as handle:
        tmp = Path(handle.name)
    try:
        subprocess.run(
            [
                "curl",
                "--fail",
                "--silent",
                "--show-error",
                "--location",
                "--retry",
                "3",
                "--max-time",
                "180",
                "--output",
                str(tmp),
                url,
            ],
            check=True,
        )
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def fetch() -> None:
    """Retrieve the released orders and datasets and verify their Git blob identities."""
    rev = CONFIG["citb_revision"]
    tree = RAW / "citb-tree.json"
    if not tree.exists():
        download(f"https://api.github.com/repos/hyintell/CITB/git/trees/{rev}?recursive=1", tree)
    listing = read(tree)
    if listing["sha"] != rev or listing["truncated"]:
        raise ValueError("Incomplete CITB release index")
    objects = {r["path"]: r["sha"] for r in listing["tree"] if r["type"] == "blob"}

    def verified(name: str) -> dict:
        path = RAW / name
        if not path.exists():
            download(f"https://raw.githubusercontent.com/hyintell/CITB/{rev}/{name}", path)
        data = path.read_bytes()
        header = f"blob {len(data)}\0".encode()
        if hashlib.sha1(header + data).hexdigest() != objects[name]:
            raise ValueError(f"Git blob verification failed for {name}")
        return dict(path=name, bytes=len(data), sha256=file_hash(path))

    orders = [order_path(h, o) for h in (19, 38) for o in (1, 2, 3)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        files = list(pool.map(verified, orders))
        tasks = (RAW / order_path(38, 1)).read_text().splitlines()
        members = [f"data/tasks/{t}.json" for t in tasks]
        members += [f"{WARM}/{s}/{ARROW}" for s in ("train", "dev", "test")]
        members += [
            f"{UNSEEN}/{ARROW}",
            f"{SPLITS}/multitask_100_train_tasks.txt",
            f"{SPLITS}/test_tasks.txt",
        ]
        files += list(pool.map(verified, members))
    save(ROOT / "sources.json", dict(revision=rev, files=files))
    print(f"Verified {len(files)} CITB files", flush=True)


def fetch_scorer() -> None:
    """Record the exact upstream scorer used in the GPU parity check."""
    rev = CONFIG["scorer_revision"]
    sources = {}
    for name in ("__init__", "rouge_scorer", "scoring", "tokenizers", "tokenize"):
        member = f"rouge/{name}.py"
        path = RAW / "tk-instruct" / member
        download(f"https://raw.githubusercontent.com/yizhongw/Tk-Instruct/{rev}/src/{member}", path)
        sources[member] = file_hash(path)
    save(ROOT / "scorer-source.json", dict(revision=rev, sha256=sources))
