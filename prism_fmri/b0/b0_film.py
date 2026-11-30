# -*- coding: utf-8 -*-
# B-0 (11-30): TRELLIS SLat flow(텍스트판) 블록마다 FiLM 주입 h ← h(1 + γ) + β, [γ, β] = Linear(z), 처음 값 0 (zero-init → 시작은 원래 결과와 같음)
#  z = 세부 값 (PC1, PC2) [B, 2]. z가 None이면 주입 없음(원래 모델 그대로). 블록 출력 SparseTensor의 batch 번호(coords[:, 0])로 물체별 γ · β를 고른다.
import torch, torch.nn as nn


class FiLM(nn.Module):
    def __init__(self, n_blocks=12, ch=768, zin=2):
        super().__init__()
        self.nb, self.ch = n_blocks, ch
        self.lin = nn.Linear(zin, n_blocks * 2 * ch)
        nn.init.zeros_(self.lin.weight); nn.init.zeros_(self.lin.bias)
        self.z = None; self._h = []

    def attach(self, flow):
        assert len(flow.blocks) == self.nb, (len(flow.blocks), self.nb)
        for i, blk in enumerate(flow.blocks):
            self._h.append(blk.register_forward_hook(self._hook(i)))
        return self

    def _hook(self, i):
        def f(m, inp, out):
            if self.z is None: return out
            g = self.lin(self.z.float()).view(-1, self.nb, 2, self.ch)[:, i]   # [B, 2, C]
            b = out.coords[:, 0].long()
            if g.shape[0] == 1: b = torch.zeros_like(b)                        # 추론: CFG 두 번 호출 모두 같은 z
            return out.replace(out.feats * (1 + g[b, 0].to(out.feats.dtype)) + g[b, 1].to(out.feats.dtype))
        return f
