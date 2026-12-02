"""Build an independently auditable campaign release from the sealed worker records."""

import argparse
from hashlib import sha256
from pathlib import Path
import time

from .protocol import read_json, save_json
from .report import build
from .summarize import summarize
from .verify import records_check, scorer_check


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path,help="Sealed cluster run or read-only measurement mirror")
    parser.add_argument("inputs",type=Path,help="Directory containing pinned oaks-babi.json and oaks-evaluate.py")
    parser.add_argument("out",type=Path,help="Campaign artifact directory")
    args=parser.parse_args()
    data=args.inputs/"oaks-babi.json"
    print("Reducing worker records and paired question trajectories into",args.out,flush=True)
    summarize(args.run,data,args.out)
    print("Checking immutable predictions against the upstream scorer",flush=True)
    scorer_check(args.out,args.inputs/"oaks-evaluate.py",data)
    records_check(args.run,args.out,data)
    print("Rendering figures and research report",flush=True)
    build(args.out)
    clock=read_json(args.out/"manifest.json")["clock"]
    files=sorted(p for p in args.out.rglob("*") if p.is_file() and p.name!="release.json")
    save_json(args.out/"release.json",dict(
        campaign_run=read_json(args.out/"manifest.json")["campaign"],release_epoch=time.time(),campaign_start=clock["start_epoch"],
        elapsed_seconds_from_start=time.time()-clock["start_epoch"],
        files={p.relative_to(args.out).as_posix():{"bytes":p.stat().st_size,"sha256":sha256(p.read_bytes()).hexdigest()}
               for p in files}))


if __name__=="__main__":
    main()
