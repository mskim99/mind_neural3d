# A24: Appearance 켬 · 끔을 선행 논문 지표로 다시 재기 (이미 있는 R2 렌더만 읽음)
# 지표: DISTS(+texture/structure 항) · AlexNet(2)/(5) 2-way · PixCorr (MindEye 공개 코드 방식) · SIFID (SinGAN 방식)
# 보조: DISTS 기준 = 자극 프레임 (생성 6뷰 x 프레임 전 쌍)
import argparse, json, os, sys, time
import numpy as np
import torch, torch.nn.functional as F
from PIL import Image
from scipy import linalg

ap = argparse.ArgumentParser()
ap.add_argument('--sets', required=True)  # "1:base:a12_Rnb,1:all:A14S3_a14_s1,..."
ap.add_argument('--out_root', default='/home/oem/jhj/fair_eval/fair_eval/out')
ap.add_argument('--gt', default='/home/oem/jhj/fair_eval/fair_eval/gt_render/R2fix')   # 12-23: 고친 GT
ap.add_argument('--frames', default='/home/oem/jhj/MinD-3D++/data/shape_targets/frames')
ap.add_argument('--out', required=True)
ap.add_argument('--no_sifid', action='store_true')
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)
dev = 'cuda'
torch.backends.cudnn.benchmark = True

def load_white(p):
    im = Image.open(p)
    if im.mode == 'RGBA':
        bg = Image.new('RGBA', im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    im = im.convert('RGB')
    if im.size != (1024, 1024):
        im = im.resize((1024, 1024), Image.BICUBIC)
    return torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)  # uint8 3xHxW

def to_f(x):  # uint8 NCHW -> float [0,1] on GPU
    return x.to(dev).float() / 255.

# ---- models
from torchvision.models import alexnet, AlexNet_Weights, inception_v3, Inception_V3_Weights
from torchvision.models.feature_extraction import create_feature_extractor
alex = create_feature_extractor(alexnet(weights=AlexNet_Weights.IMAGENET1K_V1), return_nodes=['features.4', 'features.11']).to(dev).eval()
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

import DISTS_pytorch
from DISTS_pytorch import DISTS
dists = DISTS(load_weights=False)
_w = torch.load(os.path.join(os.path.dirname(DISTS_pytorch.__file__), 'weights.pt'))  # 패키지 기본 가중치 (원 코드는 sys.prefix에서 찾음)
dists.alpha.data = _w['alpha']; dists.beta.data = _w['beta']
dists = dists.to(dev).eval()

def dists_terms(x, y):  # x,y float [0,1] Nx3x256x256 -> (dists, tex, struct)
    with torch.no_grad():
        f0 = dists.forward_once(x); f1 = dists.forward_once(y)
        w_sum = dists.alpha.sum() + dists.beta.sum()
        al = torch.split(dists.alpha / w_sum, dists.chns, dim=1)
        be = torch.split(dists.beta / w_sum, dists.chns, dim=1)
        d1 = 0; d2 = 0; c1 = c2 = 1e-6
        for k in range(len(dists.chns)):
            xm = f0[k].mean([2, 3], keepdim=True); ym = f1[k].mean([2, 3], keepdim=True)
            S1 = (2 * xm * ym + c1) / (xm ** 2 + ym ** 2 + c1)
            d1 = d1 + (al[k] * S1).sum(1, keepdim=True)
            xv = ((f0[k] - xm) ** 2).mean([2, 3], keepdim=True); yv = ((f1[k] - ym) ** 2).mean([2, 3], keepdim=True)
            cov = (f0[k] * f1[k]).mean([2, 3], keepdim=True) - xm * ym
            S2 = (2 * cov + c2) / (xv + yv + c2)
            d2 = d2 + (be[k] * S2).sum(1, keepdim=True)
        sa = sum(a.sum() for a in al); sb = sum(b.sum() for b in be)
        score = 1 - (d1 + d2).flatten()
        tex = (sa - d1).flatten(); st = (sb - d2).flatten()  # score = tex + st
    return score.cpu().numpy(), tex.cpu().numpy(), st.cpu().numpy()

def r256(x):
    return F.interpolate(x, size=(256, 256), mode='bilinear', align_corners=False, antialias=True)

if not args.no_sifid:
    inc = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1, aux_logits=True, init_weights=False)
    blk0 = torch.nn.Sequential(inc.Conv2d_1a_3x3, inc.Conv2d_2a_3x3, inc.Conv2d_2b_3x3, torch.nn.MaxPool2d(3, 2)).to(dev).eval()
    def sifid_stats(x):  # x float [0,1] 1x3xHxW
        with torch.no_grad():
            a = blk0(2 * x - 1)[0]  # 64xhxw
        a = a.flatten(1).T.double().cpu().numpy()
        return a.mean(0), np.cov(a, rowvar=False)
    def frechet(m1, s1, m2, s2):
        diff = m1 - m2
        cs, _ = linalg.sqrtm(s1.dot(s2), disp=False)
        if not np.isfinite(cs).all():
            off = np.eye(s1.shape[0]) * 1e-6
            cs = linalg.sqrtm((s1 + off).dot(s2 + off))
        cs = cs.real
        return float(diff.dot(diff) + np.trace(s1) + np.trace(s2) - 2 * np.trace(cs))

def two_way(pred_f, real_f):  # MindEye two_way_identification, per-object
    r = np.corrcoef(real_f, pred_f)
    n = len(real_f)
    r = r[:n, n:]
    cong = np.diag(r)
    succ = r < cong
    return np.sum(succ, 0) / (n - 1)

sets = [s.split(':') for s in args.sets.split(',')]
uids = sorted(os.listdir(args.gt))
gt_cache = {}
t0 = time.time()
for si, (sub, role, name) in enumerate(sets):
    outp = f'{args.out}/{name}.npz'
    if os.path.exists(outp):
        print(f'[{si+1}/{len(sets)}] skip {name}', flush=True); continue
    sd = f'{args.out_root}/{name}/render_R2'
    have = set(os.listdir(sd))
    us = [u for u in uids if u in have]
    assert len(us) == 104, (name, len(us))
    if 'uids' not in gt_cache:
        gt_cache['uids'] = us
    assert us == gt_cache['uids']
    N = len(us)
    R = {k: np.zeros((N, 6)) for k in ['dists', 'dtex', 'dstr', 'alex2', 'alex5', 'pixcorr', 'sifid']}
    R['dists_stim'] = np.zeros((N, 36))
    gen_all = []
    for v in range(6):
        gen = torch.stack([load_white(f'{sd}/{u}/{v}.png') for u in us])
        if v not in gt_cache:
            gt_cache[v] = torch.stack([load_white(f'{args.gt}/{u}/{v}.png') for u in us])
        gt = gt_cache[v]
        gen_all.append(gen)
        # PixCorr (425, bilinear)
        g = F.interpolate(to_f(gen), size=(425, 425), mode='bilinear', align_corners=False).flatten(1).cpu().numpy()
        t = F.interpolate(to_f(gt), size=(425, 425), mode='bilinear', align_corners=False).flatten(1).cpu().numpy()
        R['pixcorr'][:, v] = [np.corrcoef(t[i], g[i])[0, 1] for i in range(N)]
        # AlexNet 2-way (Resize 256 bilinear + ImageNet norm)
        fp = {'features.4': [], 'features.11': []}; fr = {'features.4': [], 'features.11': []}
        with torch.no_grad():
            for b in range(0, N, 26):
                for src, dst in ((gen, fp), (gt, fr)):
                    x = F.interpolate(to_f(src[b:b + 26]), size=(256, 256), mode='bilinear', align_corners=False)
                    o = alex((x - MEAN) / STD)
                    for k in dst: dst[k].append(o[k].float().flatten(1).cpu())
        R['alex2'][:, v] = two_way(torch.cat(fp['features.4']).numpy(), torch.cat(fr['features.4']).numpy())
        R['alex5'][:, v] = two_way(torch.cat(fp['features.11']).numpy(), torch.cat(fr['features.11']).numpy())
        # DISTS vs GT (same view)
        for b in range(0, N, 26):
            s_, te, st = dists_terms(r256(to_f(gen[b:b + 26])), r256(to_f(gt[b:b + 26])))
            R['dists'][b:b + 26, v] = s_; R['dtex'][b:b + 26, v] = te; R['dstr'][b:b + 26, v] = st
        # SIFID (native 1024)
        if not args.no_sifid:
            for i in range(N):
                m1, s1 = sifid_stats(to_f(gen[i:i + 1])); m2, s2 = sifid_stats(to_f(gt[i:i + 1]))
                R['sifid'][i, v] = frechet(m1, s1, m2, s2)
    # DISTS vs stimulus frames: 6 gen views x 6 frames
    for i, u in enumerate(us):
        fr_ = torch.stack([load_white(f'{args.frames}/{u}/{k}.png') for k in range(6)])
        g6 = torch.stack([gen_all[v][i] for v in range(6)])
        x = r256(to_f(g6)).repeat_interleave(6, 0)   # v-major
        y = r256(to_f(fr_)).repeat(6, 1, 1, 1)
        s_, _, _ = dists_terms(x, y)
        R['dists_stim'][i] = s_
    np.savez(outp, uids=np.array(us), sub=int(sub), role=role, name=name, **R)
    el = time.time() - t0; done = si + 1
    eta = el / done * (len(sets) - done)
    print(f'[{done}/{len(sets)}] {name} dists={R["dists"].mean():.4f} a2={R["alex2"].mean():.3f} a5={R["alex5"].mean():.3f} pix={R["pixcorr"].mean():.4f} sifid={R["sifid"].mean():.3f} stim={R["dists_stim"].mean():.4f} | {el/done:.0f}s/set, ETA {time.strftime("%H:%M", time.localtime(time.time()+eta))}', flush=True)
print('A24_METRICS_DONE', flush=True)
