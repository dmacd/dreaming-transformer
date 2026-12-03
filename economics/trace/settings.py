"""Registered development candidates and shared deployment protocol."""
from economics.methods import Setting

FAMILIES=("dt","replay","osft","retrieval")
GRID={
    "dt":[(.035,.10,1.,1,3e-5),(.30,.60,.50,2,3e-5),(.10,.30,.50,1,1e-5),
          (.10,.60,1.,1,3e-5),(.30,.30,0.,2,1e-5),(.035,.30,.25,2,1e-5),
          (.10,.10,1.,2,3e-5),(.30,.60,1.,1,1e-5)],
    "replay":[(0.,False,1,3e-5),(2.,False,2,3e-5),(.25,False,1,1e-5),
              (1.,True,1,3e-5),(.5,False,2,1e-5),(2.,True,1,1e-5),
              (1.,False,1,3e-5),(.25,True,2,3e-5)],
    "osft":[(.75,.01,1),(.25,.05,2),(.50,.005,1),(.25,.01,1),
            (.75,.05,2),(.50,.025,2),(.25,.0025,1),(.75,.025,1)],
    "retrieval":[(128,256,True),(256,1024,False),(128,512,False),(64,256,False),
                 (256,512,True),(128,1024,False),(64,512,True),(256,512,False)],
}


def setting(family, index):
    args=GRID[family][index]
    if family=="dt":
        write,practice,tail,passes,lr=args
        return Setting(family,written_ratio=write,practice_ratio=practice,final_fraction=tail,passes=passes,lr=lr)
    if family=="replay":
        ratio,recency,passes,lr=args
        return Setting(family,replay_ratio=ratio,recency=recency,passes=passes,lr=lr)
    if family=="osft":
        rank,lr,passes=args
        return Setting(family,rank=rank,lr=lr,passes=passes)
    passage,evidence,recent=args
    return Setting(family,passage=passage,evidence=evidence,recent_only=recent)

