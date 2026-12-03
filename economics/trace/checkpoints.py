"""Inventory and hash the selected confirmation checkpoints on their storage host."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

from economics.cluster import RESULTS
from economics.protocol import read_json,save_json
from .stream import CONFIRM


def file_hash(path):
    digest=sha256()
    with path.open("rb") as f:
        for buf in iter(lambda:f.read(4*1024*1024),b""):
            digest.update(buf)
    return dict(file=str(path),bytes=path.stat().st_size,sha256=digest.hexdigest())


def main():
    frozen=read_json(RESULTS/"frozen.json")
    root=RESULTS/"trajectories/confirmation"
    manifest={}
    for family,number in frozen["selected"].items():
        for seed in CONFIRM:
            p=root/f"{family}-{number}"/str(seed)
            commit=read_json(p/"committed.json")
            if commit["stage"]!=50:
                raise ValueError(f"Unfinished checkpoint {p}")
            if family=="retrieval":
                files=[p/"retrieval-state.json"]
            else:
                pointer=p/"checkpoints/latest.json"
                folder=pointer.parent/read_json(pointer)["directory"]
                files=[pointer,*sorted(f for f in folder.iterdir() if f.is_file())]
                if not (folder/".metadata").exists():
                    raise ValueError(folder)
            with ThreadPoolExecutor(max_workers=2) as workers:
                manifest[f"{family}/{seed}"]=dict(host="snet-cluster",stage=commit["stage"],
                                                   files=list(workers.map(file_hash,files)))
    save_json(RESULTS/"selected-checkpoints.json",manifest)


if __name__=="__main__":
    main()
