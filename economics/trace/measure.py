"""CPU evaluation inside the pinned image. Audit results never enter the learner."""
from pathlib import Path
import sys

from economics.protocol import read_json,save_json
from .analysis import Analysis
from .stream import DEV_SEED,ZIP

ROOT=Path("/results")


def main():
    mode,*args=sys.argv[1:]
    if mode=="qualify":
        plan=Analysis(ROOT,ZIP,"eval",DEV_SEED,2000)
        output=plan.qualify([3e-5,1e-5])
        save_json(ROOT/"qualification.json",output)
        print(f"{len(output['required'])}/{len(output['cells'])} source/visit cells qualify at lr={output['rate']}")
    elif mode=="policy":
        phase,family,number,seed,through,draws=args
        plan=Analysis(ROOT,ZIP,"test" if phase=="confirmation" else "eval",int(seed),int(draws))
        output=plan.trajectory(phase,family,int(number),int(through),read_json(ROOT/"qualification.json"))
        path=ROOT/"analysis"/phase/f"{family}-{number}"/seed/f"through-{through}-draws-{draws}.json"
        save_json(path,output)
        print(phase,family,number,seed,through,output["joint_margin"],output["seconds"])
    else:
        raise ValueError(mode)


if __name__=="__main__":
    main()

