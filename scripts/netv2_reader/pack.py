import glob,json,sys
import numpy as np
B="/vol/bitbucket/fr1226/porygon-ws-netv2/council/cause-20261219/"
pos=json.load(open(B+"in/positions.json")); info=pos["positions"]
rows=[]; skip=0
def grid(side,key,k):
    out=np.full((3,8,12),np.nan,np.float32)
    n=[0,0,0]
    for kk,t,r in zip(side["k"],side[key],side["r"+key[1]]):
        o=kk%3
        if n[o]<8:
            t=list(t)[:12]; t+= [float(r)]*(12-len(t)); out[o,n[o]]=t; n[o]+=1
    return out
X=dict(wa=[],wb=[],wra=[],wrb=[],t=[],top=[],v=[],pri=[],seed=[],game=[])
for p in sorted(glob.glob(B+"judged/*.jsonl")):
    with open(p) as f:
        seed=int(json.loads(f.readline())["seed"])
        for line in f:
            if not line.endswith("\n"): break
            r=json.loads(line)
            if r["kind"]!="root" or "t" not in r or "w" not in r: skip+=1; continue
            i=info[f"{seed}:{r['id']}"]
            if any(r["t"]["ends"][str(r[m])][1] for m in "ab") or len(i["ra"])<8: skip+=1; continue
            kt=np.array(r["t"]["k"]); kw=np.array(r["w"]["k"])
            if min((kt%3==o).sum() for o in range(3))<4 or max(8-(kw%3==o).sum() for o in range(3))>4: skip+=1; continue
            a,b=np.array(r["t"]["ra"],float),np.array(r["t"]["rb"],float)
            X["wa"].append(grid(r["w"],"ta",kw)); X["wb"].append(grid(r["w"],"tb",kw))
            X["t"].append([(a-b)[kt%3==o].mean()*100 for o in range(3)]); X["top"].append(i["top"]); X["v"].append(i["v"])
            X["seed"].append(seed); X["game"].append(int(r["id"]))
X={k:np.array(v) for k,v in X.items() if v}; X["high"]=pos["high"]; X["others"]=pos["others"]
if len(X["top"]): print(len(X["top"]),skip,{k:getattr(v,'shape',v) for k,v in X.items()},list(i)[:20],file=sys.stderr)
np.savez_compressed(sys.argv[1],**X)
