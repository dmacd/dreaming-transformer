"""Run the registered campaign with an isolated, resumable host clock and independent GPU workers."""

import argparse
from datetime import datetime,timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign",help="Unique campaign directory name; repeat the name to resume")
    args=parser.parse_args()
    if not args.campaign.replace("-","").replace("_","").isalnum():
        parser.error("Use a campaign name containing letters, digits, underscores or hyphens")
    project=Path.home()/"dreaming-transformer-economics"
    folder=project/"runs"/args.campaign
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/"controller.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        clock=folder/"clock.json"
        if not clock.exists():
            # Start before input staging, runtime checks or any implementation-specific preparation.
            start=1796252697 if args.campaign=="oaks-babi-001" else int(time.time())
            staged=clock.with_suffix(".partial")
            staged.write_text(json.dumps({"start_epoch":start,"deadline_epoch":start+21600})+"\n")
            staged.replace(clock)
        start=json.loads(clock.read_text())["start_epoch"]
        os.environ.update(DT_ECON_CAMPAIGN=args.campaign,DT_ECON_START_EPOCH=str(start))
        from .protocol import read_json,save_json
        if (folder/"campaign-complete.json").exists():
            print((folder/"campaign-complete.json").read_text())
            return
        from .prepare import prepare
        if time.time()>=start+21600:
            raise SystemExit("The registered execution window has ended. Use a fresh campaign name for an independent repeat.")
        def action(module,*argv):
            token=" ".join((module,*argv))
            done=folder/"controller-stages.json"
            complete=read_json(done) if done.exists() else []
            if token not in complete:
                print("Running",token,"in",folder,flush=True)
                subprocess.run([sys.executable,"-u","-m","economics."+module,*argv],check=True)
                save_json(done,complete+[token])
        prepare(project)
        action("cluster","calibrate","start")
        selected=None
        for name in ("gpt2","qwen"):
            action("cluster","smoke",name)
            action("cluster","warm",name)
            action("cluster","qualify",name)
            action("evaluate",str(folder),str(project/"inputs/oaks-babi.json"),name)
            result=read_json(folder/name/"qualification.json")
            if result["qualifies"] or name=="qwen":
                action("study","pilot",name,"32")
                action("study","freeze",name)
                if read_json(folder/"protocol-freeze.json")["qualified"]:
                    selected=name
                break
        if selected:
            action("study","search",selected)
            action("study","confirm",selected)
        action("cluster","acceptance")
        action("cluster","profile")
        action("cluster","calibrate","end")
        action("delivery")



if __name__=="__main__":
    main()
