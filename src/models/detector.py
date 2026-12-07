"""Detector family C1..C27 on a timm EfficientNet-B4 (DeepfakeBench-equivalent baseline) with the optional
high-frequency stream, confidence gate, auxiliary dense head and band-pooled loss (protocol §3.2), generalised to the
K-channel region prior of design amendment 06 (§3): per-region gates G_k = (1-c)·P̃_k, per-region HF projections φ_k,
an HF auxiliary head, and region-pooled MIL losses on both auxiliary heads (K = 1 reduces to C12's A4′)."""
from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from .hf_branch import HFBranch, conv_block

GATES = {"none", "P", "one_minus_c", "c_times_P", "one_minus_c_times_P"}
HF_MAPS = {"shared", "per_region", "shared_weighted"}     # φ | φ_k (06 §3.2 b) | (1-c)·Σ w_k P̃_k · φ (06 §3.2 a, C21)
REGION_LOSSES = {"none", "mil", "per_region"}             # A4′_K: log-mean-exp over regions | video label on every region (C27)

try:
    from ..data.priors import KINDS as _KINDS
except Exception:  # pragma: no cover
    _KINDS = {"BO": ["band", "eyes", "nose", "mouth", "skin"], "B": ["band"], "O": ["eyes", "nose", "mouth", "skin"], "F": ["face"], "U": [0] * 5}


def prior_channels(cfg: dict) -> int:
    pc = cfg["data"].get("prior", {})
    return len(_KINDS[pc.get("kind", "BO")]) if pc.get("type", "sdf") == "region" else 1

# EfficientNet-B4 (timm) block index -> output stride; stride 8 after blocks[2], 16 after blocks[4], 32 after blocks[6]
_S8, _S16, _S32 = 2, 4, 6


class Detector(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        m = cfg["model"]
        self.stream = m.get("stream", "R")                     # R or RH
        self.gate = m.get("gate", "none")
        self.fusion = m.get("fusion", "late")                   # late: tail(f8 + HF) | hf_only: tail(HF) (08 F1)
        assert self.fusion in ("late", "hf_only"), self.fusion
        self.use_aux = bool(m.get("aux_head"))                   # dense aux head (confidence c)
        self.band_loss = bool(m.get("band_loss"))                # A4' band-pooled CE (needs aux head logits)
        self.lambda_aux = float(m["aux_head"].get("lambda_aux", 1.0)) if self.use_aux else 0.0
        self.lambda_band = float(m["band_loss"].get("lambda_B", 1.0)) if self.band_loss else 0.0
        self.input_prior = m.get("input_prior", False)           # C3 (A1): extra input channels [P, SDF]
        self.feat_mod = m.get("feature_modulation", None)        # C4 (A2): (1 + alpha P) on stages | C5 (ADDNet): mask multiply
        self.K = prior_channels(cfg)                             # prior channels (1 for the legacy SDF band prior)
        self.hf_map = m.get("hf_map", "shared")
        self.use_hf_head = bool(m.get("hf_head", False))         # a^F: dense head on the HF stream (06 §3.1)
        rl = m.get("region_loss") or {}
        self.region_loss = rl.get("type", "none")
        self.lambda_R = float(rl.get("lambda_R", 1.0)); self.lambda_F = float(rl.get("lambda_F", 1.0)); self.tau = float(rl.get("tau", 1.0))
        assert self.gate in GATES, self.gate
        assert self.hf_map in HF_MAPS and self.region_loss in REGION_LOSSES
        if self.region_loss != "none":
            assert self.use_aux or self.use_hf_head, "region losses need an auxiliary head"
        if self.input_prior:
            assert self.K == 1, "input_prior (A1) uses the single-channel SDF prior"
        if self.gate != "none":
            assert self.stream == "RH", "gates only apply to the HF stream"
        if self.gate in ("one_minus_c", "c_times_P", "one_minus_c_times_P") or self.band_loss:
            assert self.use_aux, "confidence gate / band loss need the auxiliary head"

        in_chans = 3 + (2 if self.input_prior else 0)
        self.grad_ckpt = False
        self.backbone = timm.create_model(m["backbone"], pretrained=m.get("pretrained", True), num_classes=2,
                                          drop_rate=float(m.get("drop_rate", 0.0)), in_chans=3)
        # Non-EfficientNet backbones (R0-X Xception) have no stride-8/16 taps: the plain RGB classifier uses forward_features;
        # the HF / aux-head conditions (14 §3 E3) rebuild the backbone as a timm features_only net tapped at strides 8/16/32.
        self._generic = not (hasattr(self.backbone, "conv_stem") and hasattr(self.backbone, "blocks"))
        self._taps = False
        if self._generic:
            assert not self.feat_mod and not self.input_prior, "non-EfficientNet backbones: no feature modulation / input prior"
            if self.stream == "RH" or self.use_aux:
                red = timm.create_model(m["backbone"], pretrained=False, features_only=True).feature_info.reduction()
                self.backbone = timm.create_model(m["backbone"], pretrained=m.get("pretrained", True), features_only=True,
                                                  out_indices=tuple(red.index(r) for r in (8, 16, 32)))
                self._taps = True
        if self.input_prior:  # A1: widen conv_stem, new channels zero-initialised
            old = self.backbone.conv_stem
            new = nn.Conv2d(in_chans, old.out_channels, old.kernel_size, old.stride, old.padding, bias=False)
            new = type(old)(in_chans, old.out_channels, old.kernel_size, stride=old.stride, bias=False) if hasattr(old, "pad") else new
            with torch.no_grad():
                new.weight.zero_()
                new.weight[:, :3] = old.weight
            self.backbone.conv_stem = new
        with torch.no_grad():
            self.backbone.eval()
            f8_, f16_, _ = self._rgb_forward(torch.zeros(1, in_chans, 64, 64), None)
            self.backbone.train()
        c8 = f8_.shape[1] if f8_ is not None else 0
        c16 = f16_.shape[1] if f16_ is not None else 0
        self.num_head = self.backbone.feature_info.channels()[-1] if self._taps else self.backbone.num_features  # 1792 for B4
        self.c8 = c8
        hc = int(m.get("hf_channels", c8))   # HF stream width; = c8 on B4 (56), fixed to 56 on other backbones so the HF stream is identical
        assert self.stream != "RH" or hc == c8 or self.fusion == "hf_only", "late fusion adds f8 to the HF term: hf_channels must equal the stride-8 width"

        if self.use_aux:
            self.aux_head = nn.Conv2d(c16, 2, 1)
        if self.stream == "RH":
            self.hf = HFBranch(out_channels=hc)
            if self.hf_map == "per_region" and self.K > 1:   # φ_k: one 1x1 conv 56 -> 56K, every φ_k initialised from φ
                self.phi_k = nn.Conv2d(hc, hc * self.K, 1)
                with torch.no_grad():
                    self.phi_k.weight.copy_(self.hf.phi.weight.repeat(self.K, 1, 1, 1))
                    self.phi_k.bias.copy_(self.hf.phi.bias.repeat(self.K))
            if self.hf_map == "shared_weighted":
                self.beta = nn.Parameter(torch.zeros(self.K))    # w = K·softmax(β), starts uniform
            if self.use_hf_head:
                self.hf_head = nn.Conv2d(hc, 2, 1)
            tail_w = int(m.get("tail_width", 128))
            self.tail = nn.Sequential(conv_block(hc, tail_w, 2), conv_block(tail_w, tail_w, 2))
            self.classifier = nn.Linear(self.num_head + tail_w, 2)
        else:
            self.classifier = None  # use backbone.classifier
            if self._taps:  # R stream + aux head on a features_only backbone (C01A*): its own linear head, trained like the backbone's
                self.rgb_fc = nn.Linear(self.num_head, 2)
        if self.feat_mod and self.feat_mod.get("mode", "alpha") == "alpha":
            self.alpha = nn.Parameter(torch.tensor(float(self.feat_mod.get("alpha_init", 1.0))))

    def set_grad_checkpointing(self, enable: bool = True):
        self.backbone.set_grad_checkpointing(enable)
        self.grad_ckpt = enable

    def _mod_map(self, P: torch.Tensor) -> torch.Tensor:
        """Map for feature modulation. ADDNet-style (C5, mode=mask): ½(face + organs), face = Σ_k P̃_k (BO prior),
        organs = eyes + nose + mouth; legacy single-channel prior: P itself."""
        if P.shape[1] == 1 or self.feat_mod.get("mode", "alpha") != "mask":
            return P.sum(1, keepdim=True).clamp(max=1.0) if P.shape[1] > 1 else P
        face = P.sum(1, keepdim=True).clamp(max=1.0)
        organs = P[:, 1:4].sum(1, keepdim=True).clamp(max=1.0) if P.shape[1] == 5 else P[:, :3].sum(1, keepdim=True).clamp(max=1.0)
        return 0.5 * (face + organs)

    # --- RGB backbone with taps -------------------------------------------------------------
    def _rgb_forward(self, x: torch.Tensor, P: torch.Tensor | None):
        b = self.backbone
        if self._taps:
            return tuple(b(x))  # (f8, f16, f32)
        if self._generic:
            return None, None, b.forward_features(x)
        x = b.conv_stem(x)
        x = b.bn1(x)
        f8 = f16 = None
        for i, blk in enumerate(b.blocks):
            if self.grad_ckpt and self.training:
                x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
            if self.feat_mod and i in self.feat_mod.get("stages", (1, 2, 3)) and P is not None:
                Pd = F.adaptive_avg_pool2d(self._mod_map(P), x.shape[-2:]).to(x.dtype)
                x = x * Pd if self.feat_mod.get("mode", "alpha") == "mask" else x * (1.0 + self.alpha * Pd)
            if i == _S8:
                f8 = x
            elif i == _S16:
                f16 = x
        x = b.conv_head(x)
        x = b.bn2(x)
        return f8, f16, x  # x: stride 32, conv_head channels

    def forward(self, image: torch.Tensor, prior: torch.Tensor | None = None, sdf: torch.Tensor | None = None) -> dict:
        """image (B,3,H,W) normalised; prior P (B,1,H,W) in [0,1]; sdf (B,1,H,W) only for input_prior."""
        out: dict = {}
        x = image
        if self.input_prior:
            x = torch.cat([image, prior, torch.clamp(sdf, -32, 32) / 32.0], 1)
        f8, f16, f32 = self._rgb_forward(x, prior)
        g_rgb = f32.mean((2, 3))
        if self.use_aux:
            aux_logits = self.aux_head(f16)                    # (B,2,h16,w16)
            out["aux_logits"] = aux_logits
            c = torch.softmax(aux_logits.float(), 1).max(1, keepdim=True).values  # confidence (B,1,h16,w16)
            out["c16"] = c
        if self.stream == "R":
            logits = self.rgb_fc(g_rgb) if self._taps else self.backbone.get_classifier()(g_rgb)
        else:
            h = self.hf(image)                                 # (B,c8,h8,w8), already φ(·) for the shared map
            if self.use_hf_head:
                out["hf_logits"] = self.hf_head(h)             # a^F (B,2,h8,w8)
            if self.gate == "none":
                hf_term = h
            else:
                P8 = F.adaptive_avg_pool2d(prior, h.shape[-2:])                # (B,K,h8,w8); = f8 size on B4
                if self.gate == "P":
                    G = P8
                else:
                    c8 = F.interpolate(out["c16"], size=h.shape[-2:], mode="bilinear", align_corners=False)
                    if self.gate == "one_minus_c":
                        G = (1 - c8).expand(-1, P8.shape[1], -1, -1) / P8.shape[1]
                    elif self.gate == "c_times_P":
                        G = c8 * P8
                    else:
                        G = (1 - c8) * P8                                     # G_k = (1-c)·P̃_k
                out["G"] = G
                G = G.to(h.dtype)
                if self.hf_map == "per_region" and self.K > 1:               # Σ_k G_k ⊙ φ_k(h)
                    hk = self.phi_k(h).view(h.shape[0], self.K, h.shape[1], h.shape[2], h.shape[3])
                    hf_term = (G.unsqueeze(2) * hk).sum(1)
                elif self.hf_map == "shared_weighted" and self.K > 1:        # (Σ_k w_k G_k) ⊙ φ(h)
                    w = self.K * torch.softmax(self.beta, 0)
                    hf_term = (G * w.view(1, -1, 1, 1).to(G.dtype)).sum(1, keepdim=True) * h
                else:                                                         # shared φ: G summed over channels (K = 1: unchanged)
                    hf_term = G.sum(1, keepdim=True) * h
            # fusion "late" (01/06): tail(f8 + HF term); "hf_only" (08 fix F1): tail(HF term) -> the tail descriptor is pure
            # region-gated HF evidence, not dominated by the RGB stride-8 features, and the classifier concatenates it to g_rgb.
            fused = hf_term if self.fusion == "hf_only" else f8 + hf_term
            t = self.tail(fused).mean((2, 3))
            logits = self.classifier(torch.cat([g_rgb, t], 1))
        out["logits"] = logits
        return out

    @staticmethod
    def _pooled_logit(a: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
        """z_k = Σ_x P̃_k(x)·[a_fake(x) − a_real(x)] / Σ_x P̃_k(x)  ->  (B,K)."""
        Pd = F.adaptive_avg_pool2d(P.float(), a.shape[-2:])
        diff = (a[:, 1] - a[:, 0]).float().unsqueeze(1)                       # (B,1,h,w)
        return (Pd * diff).sum((2, 3)) / Pd.sum((2, 3)).clamp_min(1e-6)

    def _region_loss(self, a: torch.Tensor, P: torch.Tensor, label: torch.Tensor, valid: torch.Tensor | None, region_label: torch.Tensor | None) -> torch.Tensor:
        """A4′_K. MIL: s = τ·log-mean-exp_k(z_k/τ) over valid regions, BCE(s, y). per_region (C27) or mask labels (C19):
        mean_k BCE(z_k, y_k). K = 1 is exactly the band-pooled loss A4′ of C12."""
        z = self._pooled_logit(a, P)                                          # (B,K)
        B, K = z.shape
        v = torch.ones_like(z, dtype=torch.bool) if valid is None else valid.to(z.device).bool()
        v = v | (~v.any(1, keepdim=True))                                     # a frame with no valid region keeps all regions
        y = label.float()
        if region_label is not None:                                          # C19: y_k from the manipulation mask; -1 = unknown -> MIL
            yk = region_label.to(z.device)
            known = (yk >= 0).all(1)
            l_sup = F.binary_cross_entropy_with_logits(z, yk.clamp_min(0).float(), reduction="none")
            l_sup = (l_sup * v).sum(1).div(v.sum(1))
            zt = (z / self.tau).masked_fill(~v, float("-inf"))
            s = self.tau * (torch.logsumexp(zt, 1) - torch.log(v.sum(1).float()))
            l_mil = F.binary_cross_entropy_with_logits(s, y, reduction="none")
            return torch.where(known, l_sup, l_mil).mean()
        if self.region_loss == "per_region":
            l = F.binary_cross_entropy_with_logits(z, y.view(-1, 1).expand(-1, K), reduction="none")
            return (l * v).sum(1).div(v.sum(1)).mean()
        zt = (z / self.tau).masked_fill(~v, float("-inf"))
        s = self.tau * (torch.logsumexp(zt, 1) - torch.log(v.sum(1).float()))  # log-mean-exp over valid regions
        return F.binary_cross_entropy_with_logits(s, y)

    def losses(self, out: dict, label: torch.Tensor, prior: torch.Tensor | None, valid: torch.Tensor | None = None,
               region_label: torch.Tensor | None = None, mask_dense: torch.Tensor | None = None) -> dict:
        """Total = CE(global) + λ_aux·dense CE + λ_B·band-pooled CE (legacy A4′) + λ_R·region loss (RGB aux head)
        + λ_F·region loss (HF aux head). Dense CE uses the video label, or the mask position label when given (C19). fp32."""
        L = {"global": F.cross_entropy(out["logits"].float(), label)}
        if self.use_aux and self.lambda_aux > 0:
            a = out["aux_logits"].float()
            dense_label = label.view(-1, 1, 1).expand(-1, a.shape[2], a.shape[3])
            if mask_dense is not None:                                        # C19 position labels where known (mask >= 0), else video label
                md = F.adaptive_avg_pool2d(mask_dense.float().clamp_min(0), a.shape[-2:]).squeeze(1)
                known = (mask_dense.float().flatten(1).min(1).values >= 0).view(-1, 1, 1)
                dense_label = torch.where(known, md.ge(0.5).long() * label.view(-1, 1, 1), dense_label)
            L["aux"] = self.lambda_aux * F.cross_entropy(a, dense_label)
        if self.band_loss:  # legacy C12 path (single-channel prior)
            a = out["aux_logits"].float()
            P16 = F.adaptive_avg_pool2d(prior.float(), a.shape[-2:])
            w = P16 / P16.sum((2, 3), keepdim=True).clamp_min(1e-6)
            pooled = (a * w).sum((2, 3))
            L["band"] = self.lambda_band * F.cross_entropy(pooled, label)
        if self.region_loss != "none":
            if self.use_aux and self.lambda_R > 0:
                L["region_rgb"] = self.lambda_R * self._region_loss(out["aux_logits"], prior, label, valid, region_label)
            if self.use_hf_head and self.lambda_F > 0:
                L["region_hf"] = self.lambda_F * self._region_loss(out["hf_logits"], prior, label, valid, region_label)
        L["total"] = sum(L.values())
        return L


def build_model(cfg: dict) -> Detector:
    return Detector(cfg)
