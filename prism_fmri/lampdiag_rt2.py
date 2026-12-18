# -*- coding: utf-8 -*-
# 램프진단 ② 보충: test GT 메시가 서버에 없어 data/shape_targets/voxels(점 20만 64³ 점유, ShapeNet 축)를 TRELLIS 축으로 바꿔 같은 왕복
import os, sys, glob, json, numpy as np, torch
os.environ.setdefault("SPCONV_ALGO", "native"); os.environ.setdefault("ATTN_BACKEND", "xformers")
sys.path.insert(0, "/home/oem/jhj/meshgen_tools/repo/third_party/TRELLIS")
from trellis import models as TM
from PIL import Image
W = "/home/oem/jhj/MinD-3D++"; O = W + "/prism_lampdiag"; HUB = os.path.join(os.environ.get("HF_HOME", ""), "hub")
CK = os.path.join(os.path.dirname(sorted(glob.glob(HUB + "/models--microsoft--TRELLIS-image-large/snapshots/*/pipeline.json"))[-1]), "ckpts")
ENC = TM.from_pretrained(CK + "/ss_enc_conv3d_16l8_fp16").cuda().eval(); DEC = TM.from_pretrained(CK + "/ss_dec_conv3d_16l8_fp16").cuda().eval()
tr = lambda g: np.flip(g.transpose(0, 2, 1), axis=1).copy()
ld = lambda f: np.unpackbits(np.load(f))[: 64 ** 3].reshape(64, 64, 64).astype(bool)
pts = lambda o: np.argwhere(o).astype(np.float32) / 64 - 0.5
def thin(o):
    p = np.pad(o, 1); c = p[1:-1, 1:-1, 1:-1]; t = np.zeros_like(c)
    for ax in range(3):
        a = np.roll(p, 1, ax)[1:-1, 1:-1, 1:-1]; b = np.roll(p, -1, ax)[1:-1, 1:-1, 1:-1]; t |= c & ~a & ~b
    return float(t.sum() / max(c.sum(), 1))
def proj(o, path):
    ims = [np.where(np.rot90(o.any(ax)), 80, 255).astype(np.uint8) for ax in (1, 0, 2)]
    Image.fromarray(np.concatenate([np.pad(i, 2, constant_values=200) for i in ims], 1)).resize((3 * 68 * 3, 68 * 3), Image.NEAREST).save(path)
TE = [l.strip().split("/") for l in open(W + "/data/fMRI-Shape/annotations/core_test_list.txt") if l.strip()]; byc = {}
for c, u in TE: byc.setdefault(c, []).append(u)
L = [(c, u) for c, u in TE if c == "03636649"] + [(c, u) for c in sorted(byc) if c != "03636649" for u in byc[c][:2]]
R = {}
for c, u in L:
    f = W + "/data/shape_targets/voxels/" + u + ".npy"
    if not os.path.exists(f): print("없음", u); continue
    g = tr(ld(f))
    with torch.no_grad(): r = (DEC(ENC(torch.from_numpy(g.astype(np.float32))[None, None].cuda(), sample_posterior=False))[0, 0] > 0).cpu().numpy()
    A, B = torch.from_numpy(pts(g)).cuda(), torch.from_numpy(pts(r)).cuda(); d = torch.cdist(A, B)
    R[u] = {"cat": c, "n_gt": int(g.sum()), "iou": float((g & r).sum() / (g | r).sum()), "miss": float((g & ~r).sum() / g.sum()), "cd": float((d.min(1).values.mean() + d.min(0).values.mean()) / 2), "thin_gt": thin(g)}
    proj(g, O + "/rt/test_" + c + "_" + u[:8] + "_gt.png"); proj(r, O + "/rt/test_" + c + "_" + u[:8] + "_rt.png")
    print(c, u[:8], R[u], flush=True)
json.dump(R, open(O + "/roundtrip_test.json", "w"), indent=1)
for nm, sel in (("램프", lambda c: c == "03636649"), ("그 밖", lambda c: c != "03636649")):
    v = [e for e in R.values() if sel(e["cat"])]; print("STAT", nm, len(v), {k: round(float(np.mean([e[k] for e in v])), 4) for k in ("n_gt", "iou", "miss", "cd", "thin_gt")})
