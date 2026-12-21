import numpy as np, json
W="/home/oem/jhj/MinD-3D++"
Z=np.load(f"{W}/prism_a9/app_target_global.npz")
s12=lambda t: (((t-Z["mt"])/Z["sdt"])@Z["Vt"][:2].T-Z["mp"])/Z["sdp"]
APP={str(k).split("/")[-1]: Z["app"][i].astype(np.float64) for i,k in enumerate(Z["keys"]) if Z["ok"][i]}
CAT={l.strip().split("/")[1]: l.strip().split("/")[0] for l in open(f"{W}/data/fMRI-Shape/annotations/core_test_list.txt") if l.strip()}
c=np.load(f"{W}/prism_s3/s1/components.npz"); names=[str(n).split("/")[-1] for n in c["name"]]
raw=c["app"].astype(np.float64)
R=json.load(open(f"{W}/from4090/a20ns/sub-0009/a20ns.json")); HM=np.array(R["head_train_app_mean"][0]); HS=np.array(R["head_train_app_sd"][0]); assert R["subs"][0]=="sub-0001"
t=(raw-HM)/HS; head=(t-t.mean(0))/t.std(0)
cx=json.load(open(f"{W}/prism_a14/s3/a_cx1_true.json")); 
def key(u): 
  m=[k for k in cx if u.startswith(k) or k.startswith(u)]; assert len(m)==1,(u,m); return m[0]
ctx=np.array([cx[key(u)] for u in names])
def rw(x,y,C):
  x=x.copy();y=y.copy()
  for q in set(C): m=C==q; x[m]-=x[m].mean(); y[m]-=y[m].mean()
  return float(np.corrcoef(x,y)[0,1])
ok=np.array([u in APP or any(k.startswith(u) for k in APP) for u in names])
def tk(u):
  if u in APP: return APP[u]
  return APP[[k for k in APP if k.startswith(u)][0]]
C=np.array([CAT[[k for k in CAT if k.startswith(u) or u.startswith(k)][0]] for u in names])
T=np.array([tk(u) if o else [np.nan,np.nan] for u,o in zip(names,ok)])
out={"n":len(names),"n_ok":int(ok.sum()),"head_train_mean":HM.tolist(),"head_train_sd":HS.tolist(),
 "head_test_raw_mean":raw.mean(0).tolist(),"head_test_raw_sd":raw.std(0).tolist(),
 "head_after_train_std_mean":t.mean(0).tolist(),"head_after_train_std_sd":t.std(0).tolist(),
 "cortex_mean":ctx.mean(0).tolist(),"cortex_sd":ctx.std(0).tolist()}
for j,s in enumerate(["s1","s2"]):
  out[f"r_head_stim_{s}"]=rw(head[ok,j],T[ok,j],C[ok]); out[f"r_cortex_stim_{s}"]=rw(ctx[ok,j],T[ok,j],C[ok]); out[f"r_head_cortex_{s}"]=rw(head[:,j],ctx[:,j],C)
  out[f"r_all_head_cortex_{s}"]=float(np.corrcoef(head[:,j],ctx[:,j])[0,1])
print(json.dumps(out,indent=1))
json.dump(out,open(f"{W}/prism_a27/check.json","w"),indent=1)
# 갈래 값 a 파일 (모듈 입력 키 = 피질 파일 키와 같게)
json.dump({key(u):[float(v[0]),float(v[1])] for u,v in zip(names,head)},open(f"{W}/prism_a27/a_head_s1.json","w"))
print("A27_CHECK_DONE")
