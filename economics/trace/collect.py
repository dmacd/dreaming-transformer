"""Collect the immutable cluster publication and verify it before exposing the local report."""
import argparse
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import time


def verify(path):
    sums=path/"SHA256SUMS"
    if not (path/"report.pdf").is_file() or not (path/"summary.json").is_file():
        raise ValueError("Incomplete report publication")
    if sums.exists():
        for line in sums.read_text().splitlines():
            expected,name=line.split("  ",1)
            if Path(name).name!=name:
                raise ValueError(name)
            h=sha256()
            with (path/name).open("rb") as fp:
                for chunk in iter(lambda:fp.read(4*1024*1024),b""):
                    h.update(chunk)
            if h.hexdigest()!=expected:
                raise ValueError(f"File digest mismatch: {name}")


def collect(campaign,parent,deadline):
    if not re.fullmatch(r"[a-z][a-z0-9-]+",campaign):
        raise ValueError(campaign)
    parent.mkdir(parents=True,exist_ok=True)
    target=parent/campaign
    if target.exists():
        verify(target)
        return
    remote=f"dreaming-transformer-economics/runs/{campaign}"
    while time.time()<deadline:
        try:
            status=subprocess.run(["ssh","-T","-o","BatchMode=yes","-o","ConnectTimeout=8","snet-cluster",
                    f"test -s {remote}/published.json"],timeout=15)
            if status.returncode!=0:
                time.sleep(45)
                continue
            staged=parent/f".{campaign}-incoming"
            staged.mkdir(exist_ok=True)
            with (staged/".collect.lock").open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                code=subprocess.run(["rsync","-az","--partial",f"snet-cluster:{remote}/publication/",str(staged)+"/"],
                                    timeout=max(60,deadline-time.time()))
                if code.returncode:
                    time.sleep(10)
                    continue
                verify(staged)
                (staged/".collect.lock").unlink()
                staged.rename(target)
                print(f"Verified publication in {target}",flush=True)
                return
        except (subprocess.TimeoutExpired,ConnectionError):
            time.sleep(10)
    raise SystemExit("The complete publication did not arrive before the local collection deadline")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("campaign")
    ap.add_argument("artifact_parent",type=Path)
    ap.add_argument("deadline",type=float)
    args=ap.parse_args()
    collect(args.campaign,args.artifact_parent,args.deadline)
