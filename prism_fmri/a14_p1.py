# -*- coding: utf-8 -*-
# A14 P1 (총괄 인계 12-16, 사용자 확인 20:01) — 목표가 복원되나, 학습 없음
#  ⓑ GT SLat(lat150, val 123)을 GS 디코더로 풀어 자극 카메라(거리 1.5 · FOV 56 · 고도 30, 방위 6개 = 자극 프레임 0 ~ 5와 같은 60° 간격)로 흰 배경 512² 렌더
#     → numpy 평가식 질감 12특징(뷰 평균) → s₁ · s₂ (a9 전체 표준화판)
#  방향 맞춤: 앞 NCAL개 물체에서 방위 오프셋 o(15° 간격) × 회전 방향(±)마다 렌더 알파 ↔ 자극 프레임 실루엣(min RGB < 235) IoU 6뷰 평균 → 가장 큰 것 하나를 전체에 씀
# 출력 <out>/p1_b.json (uid · s12 · tex · iou), <out>/rb/<uid>/{0..5}.png (렌더, 정성용)
# 사용 (meshgen venv): python a14_p1.py --trellis_repo … --lat <lat150> --val <val_uids.txt> --frames <shape_targets/frames> --app_npz … --out <폴더>
import os, sys, glob, json, argparse, numpy as np, torch
p = argparse.ArgumentParser()
p.add_argument('--trellis_repo', required=True); p.add_argument('--lat', required=True); p.add_argument('--val', required=True); p.add_argument('--frames', required=True)
p.add_argument('--app_npz', required=True); p.add_argument('--out', required=True); p.add_argument('--ncal', type=int, default=20)
a = p.parse_args(); os.makedirs(f'{a.out}/rb', exist_ok=True)
sys.path.insert(0, a.trellis_repo); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('SPCONV_ALGO', 'native'); os.environ.setdefault('ATTN_BACKEND', 'xformers'); os.environ.setdefault('SPARSE_ATTN_BACKEND', 'xformers')
import xformers.ops as xops
from xformers.ops import fmha
_mea = xops.memory_efficient_attention
def _mea_cutlass(q, k, v, attn_bias=None, p=0.0, scale=None, *, op=None, **kw):
    return _mea(q, k, v, attn_bias, p, scale, op=op if op is not None else (fmha.cutlass.FwOp, fmha.cutlass.BwOp), **kw)
xops.memory_efficient_attention = _mea_cutlass; fmha.memory_efficient_attention = _mea_cutlass
import cv2
from PIL import Image
import trellis.modules.sparse as sp
from trellis.pipelines import TrellisTextTo3DPipeline
from trellis.utils import render_utils
from a14_tex import Tex, tex_np, R
dev = 'cuda'
HUB = os.path.join(os.environ.get('HF_HOME', ''), 'hub'); TROOT = os.path.dirname(sorted(glob.glob(f'{HUB}/models--microsoft--TRELLIS-text-base/snapshots/*/pipeline.json'))[-1])
pipe = TrellisTextTo3DPipeline.from_pretrained(TROOT); pipe.cuda(); dec = pipe.models['slat_decoder_gs'].eval()
tex = Tex(a.app_npz)
V = [l.strip() for l in open(a.val) if l.strip() and os.path.exists(f'{a.lat}/{l.strip()}.npz')]


@torch.no_grad()
def gs_of(u):
    z = np.load(f'{a.lat}/{u}.npz'); co = torch.cat([torch.zeros(len(z['coords']), 1, dtype=torch.int32), torch.from_numpy(z['coords'].astype(np.int32))], 1).to(dev)
    return dec(sp.SparseTensor(feats=torch.from_numpy(z['feats']).float().to(dev), coords=co))[0]


@torch.no_grad()
def render(gs, yaws_deg, bg):
    ex, inn = render_utils.yaw_pitch_r_fov_to_extrinsics_intrinsics([float(np.deg2rad(y)) for y in yaws_deg], [float(np.deg2rad(30))] * len(yaws_deg), 1.5, 56)
    rnd = render_utils.get_renderer(gs, resolution=R, bg_color=bg)
    return [rnd.render(gs, ex[i], inn[i])['color'].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() for i in range(len(yaws_deg))]


def stim_masks(u):
    out = []
    for k in range(6):
        f = cv2.imread(f'{a.frames}/{u}/{k}.png')
        out.append(None if f is None else cv2.resize((f.min(2) < 235).astype(np.uint8), (R, R), interpolation=cv2.INTER_NEAREST).astype(bool))
    return out


def alpha_of(gs, yaws):   # 흰 · 검은 배경 두 번 → 알파
    w = render(gs, yaws, (1, 1, 1)); k = render(gs, yaws, (0, 0, 0))
    return [1 - (wi - ki).mean(-1) for wi, ki in zip(w, k)], w


iou = lambda m1, m2: float((m1 & m2).sum() / max((m1 | m2).sum(), 1))
CAND = [(s, o) for s in (1, -1) for o in range(0, 360, 15)]; SC = {c: [] for c in CAND}
for u in V[: a.ncal]:
    gs = gs_of(u); SM = stim_masks(u)
    for s, o in CAND:
        al, _ = alpha_of(gs, [o + s * 60 * k for k in range(6)])
        SC[(s, o)].append(np.mean([iou(al[k] > 0.5, SM[k]) for k in range(6) if SM[k] is not None]))
best = max(CAND, key=lambda c: np.mean(SC[c])); top = sorted(CAND, key=lambda c: -np.mean(SC[c]))[:4]
print('[align] 최고', best, round(float(np.mean(SC[best])), 4), '| 상위', [(c, round(float(np.mean(SC[c])), 3)) for c in top], flush=True)
RES = {'align': {'best_sign': best[0], 'best_offset': best[1], 'iou_cal': float(np.mean(SC[best])), 'top': [[c[0], c[1], float(np.mean(SC[c]))] for c in top]}, 'obj': {}}
for i, u in enumerate(V):
    gs = gs_of(u); yaws = [best[1] + best[0] * 60 * k for k in range(6)]; al, w = alpha_of(gs, yaws); SM = stim_masks(u); T = []
    os.makedirs(f'{a.out}/rb/{u}', exist_ok=True)
    for k in range(6):
        rgba = np.concatenate([w[k] * 255, al[k][..., None] * 255], -1).round().clip(0, 255).astype(np.uint8); Image.fromarray(rgba).save(f'{a.out}/rb/{u}/{k}.png')
        r_ = tex_np(np.ascontiguousarray((w[k] * 255).round().clip(0, 255).astype(np.uint8)[..., ::-1]))
        if r_ is not None: T.append(r_[0])
    t = np.mean(T, 0) if len(T) >= 4 else None
    s = tex.s12(torch.from_numpy(t).float().to(dev)).cpu().numpy().tolist() if t is not None else None
    RES['obj'][u] = {'s12': s, 'tex': t.tolist() if t is not None else None, 'iou': float(np.mean([iou(al[k] > 0.5, SM[k]) for k in range(6) if SM[k] is not None])), 'nview': len(T)}
    if i % 20 == 0: print(f'[b] {i + 1}/{len(V)} {u[:8]} iou {RES["obj"][u]["iou"]:.3f} s12 {s}', flush=True)
json.dump(RES, open(f'{a.out}/p1_b.json', 'w'), indent=0); print('A14_P1B_DONE', len(RES['obj']), flush=True)
