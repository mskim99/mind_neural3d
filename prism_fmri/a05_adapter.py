# -*- coding: utf-8 -*-
# A05 (총괄 인계 12-15, 사용자 확인 15:04): 텍스트판 2단계(slat_flow_txt_dit_B_64l8p2) 외형 어댑터 — IP-Adapter식 분리 cross-attention (Ye et al. 2023)
#  블록마다: 원래 문장 cross-attention 출력 h_txt = to_out(Attn(Q, K_txt, V_txt))는 그대로 두고,
#   같은 Q(원래 to_q, 얼림)로 fMRI 토큰(1374 × 1024)에 대한 attention을 한 번 더: h_ip = ip_out(Attn(Q, K_ip, V_ip)), [K_ip, V_ip] = ip_kv(토큰)
#   출력 = h_txt + h_ip. ip_out은 가중치 · 편향 0으로 시작 → step 0 출력이 Base와 똑같음 (게이트 = 출력 Linear 0 초기화)
#  학습 = ip_kv · ip_out만. 텍스트판 원래 가중치는 얼림. 텍스트판 cross-attention은 qk_rms_norm 없음(qk_rms_norm_cross 기본 False) → K_ip도 정규화 없음
#  토큰은 모델 forward 밖에서 set_ctx([B, 1374, 1024])로 넣음 (생성: 물체마다 한 번, CFG의 조건 · 빈 조건 두 번 모두 같은 토큰)
import torch, torch.nn as nn


class IPAdapter(nn.Module):
    def __init__(self, fm, tok_dim=1024):
        super().__init__()
        self.blocks = list(fm.blocks); C = self.blocks[0].cross_attn.channels; self.H = self.blocks[0].cross_attn.num_heads
        self.ip_kv = nn.ModuleList([nn.Linear(tok_dim, 2 * C) for _ in self.blocks])
        self.ip_out = nn.ModuleList([nn.Linear(C, C) for _ in self.blocks])
        for m in self.ip_out: nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        self.ctx = None; self.on = True

    def set_ctx(self, tok):   # [B, L, 1024] 또는 None (끔)
        self.ctx = tok

    def attach(self):
        from trellis.modules.sparse.attention import sparse_scaled_dot_product_attention
        for i, b in enumerate(self.blocks):
            ca = b.cross_attn; orig = ca.forward
            def fwd(x, context=None, _ca=ca, _orig=orig, _i=i):
                h = _orig(x, context)
                if not self.on or self.ctx is None: return h
                kvm, om = self.ip_kv[_i], self.ip_out[_i]; dt = kvm.weight.dtype
                q = _ca._reshape_chs(_ca._linear(_ca.to_q, x), (_ca.num_heads, -1))
                kv = kvm(self.ctx.to(dt)).to(q.feats.dtype)                      # [B, L, 2C]
                kv = kv.reshape(*kv.shape[:2], 2, _ca.num_heads, -1)              # [B, L, 2, H, Ch]
                hi = sparse_scaled_dot_product_attention(q, kv)
                hi = _ca._reshape_chs(hi, (-1,))
                return h + hi.replace(om(hi.feats.to(dt)).to(h.feats.dtype))
            ca.forward = fwd
        return self

    def state(self):
        return {'ip_kv': self.ip_kv.state_dict(), 'ip_out': self.ip_out.state_dict()}

    def load(self, sd):
        self.ip_kv.load_state_dict(sd['ip_kv']); self.ip_out.load_state_dict(sd['ip_out']); return self
