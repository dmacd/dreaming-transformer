"""Publish on the cluster even when the interactive connection is closed."""
import fcntl
from hashlib import sha256
from pathlib import Path
import os
import subprocess
import sys
import time
from zipfile import ZipFile

from economics.cluster import CACHE,IMAGE,PROJECT,RELEASE,RESULTS
from economics.protocol import read_json,save_json
from .checkpoints import main as index_checkpoints

INPUTS=PROJECT/"inputs/trace-001"
END=float(os.environ["TRACE_DEADLINE"])


def setup():
    wheels=read_json(Path(__file__).with_name("report-wheels.json"))
    directory=INPUTS/"report-packages"
    directory.mkdir(exist_ok=True)
    with (directory/".install.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        marker=directory/"wheel-digests.json"
        if marker.is_file() and read_json(marker)==wheels:
            return
        for name,digest in wheels.items():
            p=INPUTS/"report-wheels"/name
            if sha256(p.read_bytes()).hexdigest()!=digest:
                raise ValueError(f"Unexpected reporting wheel {name}")
            with ZipFile(p) as z:
                for member in z.namelist():
                    if Path(member).is_absolute() or ".." in Path(member).parts:
                        raise ValueError(member)
                z.extractall(directory)
        save_json(marker,wheels)


def offline(args,seconds):
    command=["docker","run","--rm","--network","none","--cpus=4","--user",f"{os.getuid()}:{os.getgid()}",
             "--name",f"trace-report-{int(time.time())}","-e","PYTHONPATH=/work:/work/src:/inputs/trace-001/report-packages",
             "-e","MPLCONFIGDIR=/tmp/matplotlib","-e","OPENBLAS_NUM_THREADS=1","-e","OMP_NUM_THREADS=1",
             "-v",f"{PROJECT}/inputs:/inputs:ro","-v",f"{CACHE}:/cache:ro",
             "-v",f"{RELEASE}:/work:ro","-v",f"{RESULTS}:/results",
             "-w","/work",IMAGE,"nice","-n","10","python",*args]
    subprocess.run(command,timeout=max(seconds,1),check=True)


def main():
    setup()
    offline(["-c","import matplotlib,reportlab; from economics.trace import publication; print(matplotlib.__version__,reportlab.Version)"],120)
    if "--check" in sys.argv:
        return
    out=RESULTS/"publication"
    with (RESULTS/"publication.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while time.time()<END-15*60 and not (RESULTS/"outcome.json").exists():
            time.sleep(15)
        complete=(RESULTS/"outcome.json").is_file() and read_json(RESULTS/"outcome.json")["status"]=="complete"
        if complete:
            index_checkpoints()
            offline(["-m","economics.trace.publication","/results","/results/publication"],END-time.time())
        else:
            offline(["-m","economics.trace.diagnostic","/results","/results/publication"],END-time.time())
        required=(out/"report.pdf",out/"summary.json")
        if not all(p.is_file() and p.stat().st_size for p in required):
            raise ValueError("Publication artifacts missing")
        save_json(RESULTS/"published.json",dict(epoch=time.time(),complete=complete,report=str(out/"report.pdf")))


if __name__=="__main__":
    main()
