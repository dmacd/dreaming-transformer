"""Execute an untouched-world reference only after development policies and recipes are sealed."""
from pathlib import Path
import sys

from .protocol import load_worlds, read_json
from .qualification import ROOT, diagnostic, reference


def main():
    name,world,stage=sys.argv[1:]
    frozen=read_json(ROOT/"protocol-freeze.json")
    selection=read_json(ROOT/"policy-freeze.json")
    worlds,manifest=load_worlds(Path("/inputs/oaks-babi.json"))
    if not frozen["qualified"] or frozen["model"]!=name or not selection["selected"] or world not in manifest["splits"]["confirmation"]:
        raise ValueError("No eligible frozen held-out protocol")
    if stage=="reader":
        diagnostic(name,worlds[world],manifest,tuple(frozen["cutoffs"]))
    else:
        if int(stage) not in frozen["cutoffs"]:
            raise ValueError("Unregistered reference cutoff")
        lr,p=frozen["recipe"].split("/")
        reference(name,worlds[world],int(stage),float(lr),passes=(int(p),))


if __name__=="__main__":
    main()
