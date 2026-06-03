"""
Architecture overview
---------------------
  Input [B,3,H,W]
       |
  HistoEncoder  (ShuffleV2 + SEBlock, 3 scales)
       |-- F1 [B, 32, H/4,  W/4 ]
       |-- F2 [B, 64, H/8,  W/8 ]
       |-- F3 [B,128, H/16, W/16]
       |
  GCM  (Gland Context Module, dual atrous r=2,6 + LightSelfAttention)
       |-- F3_ctx [B,128, H/16, W/16]
       |
  FPD  (Feature Pyramid Decoder, lateral add + DW refinement)
       |-- dec [B, 64, H/4, W/4]
       |
  SegHead  --> [B,1,H,W]  sigmoid mask
  BndHead  --> [B,1,H,W]  sigmoid boundary  (training only)

Parameter budget
----------------
  HistoEncoder  : ~570K
  GCM           :  ~95K
  FPD           :  ~55K
  SegHead+Bnd   :  ~25K
  FiLM+embed    :  ~20K
  Total         : ~765K - 980K  (depends on NUM_CLASSES)

Interface (identical to teacher_net)
--------------------------------------
  model = student_net(
      num_channels        = 3,
      num_classes         = 1,
      num_disease_classes = NUM_CLASSES,   # 6 for EBHI-Seg
      pretrained          = True,
      use_mixstyle        = True,
  )
  preds        = model(images, class_ids)
  seg, bnd     = model.forward_with_boundary(images, class_ids)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# MixStyle  (stain domain generalisation)
# ============================================================================

class MixStyle(nn.Module):
    """
    Mixes instance-level mean/std to simulate H&E stain variation
    across labs. Applied only during training at encoder scales 1 & 2.
    Zhou et al., ICLR 2021.
    """
    def __init__(self, p=0.5, alpha=0.1, eps=1e-6):
        super().__init__()
        self.p = p; self.alpha = alpha; self.eps = eps

    def forward(self, x):
        if not self.training or torch.rand(1).item() > self.p:
            return x
        B   = x.size(0)
        mu  = x.mean(dim=[2, 3], keepdim=True)
        var = x.var(dim=[2, 3], keepdim=True)
        sig = (var + self.eps).sqrt()
        perm = torch.randperm(B, device=x.device)
        lam  = torch.distributions.Beta(self.alpha, self.alpha) \
                   .sample((B, 1, 1, 1)).to(x.device)
        return ((x - mu) / sig) * (lam*sig + (1-lam)*sig[perm]) \
                                + (lam*mu  + (1-lam)*mu[perm])


# ============================================================================
# FiLM  (tumor-class conditioning)
# ============================================================================

class FiLMBlock(nn.Module):
    """
    Feature-wise Linear Modulation.
    Each EBHI-Seg class (adenocarcinoma, polyp, normal, etc.) has
    distinct glandular architecture. FiLM lets one model handle all 6
    classes by learning per-class channel scale + shift.
    """
    def __init__(self, embed_dim, channels):
        super().__init__()
        self.fc = nn.Linear(embed_dim, channels * 2)
        nn.init.zeros_(self.fc.weight)
        nn.init.ones_(self.fc.bias[:channels])
        nn.init.zeros_(self.fc.bias[channels:])

    def forward(self, x, cond):
        g, b = self.fc(cond).chunk(2, dim=1)
        return x * (1 + g[:, :, None, None]) + b[:, :, None, None]


# ============================================================================
# Squeeze-Excitation
# ============================================================================

class SEBlock(nn.Module):
    """
    Channel recalibration. Learns which feature channels encode
    haematoxylin (nuclear/blue) vs eosin (cytoplasmic/pink) content.
    """
    def __init__(self, c, r=4):
        super().__init__()
        mid = max(16, c // r)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(c, mid, bias=False), nn.ReLU(inplace=True),
            nn.Linear(mid, c,   bias=False), nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x)[:, :, None, None]


# ============================================================================
# Convolution helpers
# ============================================================================

def pw(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 1, bias=False),
        nn.BatchNorm2d(o), nn.ReLU6(inplace=True))


def dw(c, o, k=3, pad=1, dil=1, stride=1):
    return nn.Sequential(
        nn.Conv2d(c, c, k, stride=stride, padding=pad,
                  dilation=dil, groups=c, bias=False),
        nn.Conv2d(c, o, 1, bias=False),
        nn.BatchNorm2d(o), nn.ReLU6(inplace=True))


# ============================================================================
# ShuffleNet V2 block
# ============================================================================

class ShuffleV2(nn.Module):
    """
    stride=1 : channel split -> transform half -> cat -> shuffle.
               Identity half is completely free (zero FLOPs).
    stride=2 : both branches downsample; outputs concatenated.
    Best-in-class efficiency at channel widths < 128.
    """
    def __init__(self, i, o, stride=1):
        super().__init__()
        self.stride = stride
        if stride == 1:
            b = i // 2
            self.br = nn.Sequential(
                pw(b, b),
                nn.Conv2d(b, b, 3, 1, 1, groups=b, bias=False),
                nn.BatchNorm2d(b),
                pw(b, b))
        else:
            b = o // 2
            self.brl = nn.Sequential(
                nn.Conv2d(i, i, 3, stride, 1, groups=i, bias=False),
                nn.BatchNorm2d(i), pw(i, b))
            self.brr = nn.Sequential(
                pw(i, b),
                nn.Conv2d(b, b, 3, stride, 1, groups=b, bias=False),
                nn.BatchNorm2d(b), pw(b, b))

    @staticmethod
    def _sh(x):
        B, C, H, W = x.shape
        return x.view(B, 2, C//2, H, W).transpose(1, 2).contiguous().view(B, C, H, W)

    def forward(self, x):
        if self.stride == 1:
            a, b = x.chunk(2, 1)
            return self._sh(torch.cat([a, self.br(b)], 1))
        return torch.cat([self.brl(x), self.brr(x)], 1)


# ============================================================================
# HistoEncoder
# ============================================================================

class HistoEncoder(nn.Module):
    """
    3-scale encoder.

    Scale   Stride  Channels  Receptive field  Clinical correspondence
    ------  ------  --------  ---------------  ------------------------
    F1       /4       32       ~28px            Individual cells / nuclei
    F2       /8       64       ~60px            Crypts / glandular units
    F3       /16     128       ~120px           Gland clusters / stroma

    SE gates after each scale recalibrate haematoxylin vs eosin channels.
    MixStyle (applied externally after encoding) simulates stain variation.
    """
    def __init__(self, in_c=3):
        super().__init__()

        # Stem: 3->24, stride 2  (/2)
        self.stem = nn.Sequential(
            nn.Conv2d(in_c, 24, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24), nn.ReLU6(inplace=True))

        # Scale 1: 24->32, stride 2  (/4)
        self.s1 = nn.Sequential(
            ShuffleV2(24, 32, stride=2),
            ShuffleV2(32, 32, stride=1),
            ShuffleV2(32, 32, stride=1),
            ShuffleV2(32, 32, stride=1))
        self.se1 = SEBlock(32)

        # Scale 2: 32->64, stride 2  (/8)
        self.s2 = nn.Sequential(
            ShuffleV2(32, 64, stride=2),
            ShuffleV2(64, 64, stride=1),
            ShuffleV2(64, 64, stride=1),
            ShuffleV2(64, 64, stride=1),
            ShuffleV2(64, 64, stride=1))
        self.se2 = SEBlock(64)

        # Scale 3: 64->128, stride 2  (/16)
        self.s3 = nn.Sequential(
            ShuffleV2(64, 128, stride=2),
            ShuffleV2(128, 128, stride=1),
            ShuffleV2(128, 128, stride=1),
            ShuffleV2(128, 128, stride=1),
            ShuffleV2(128, 128, stride=1))
        self.se3 = SEBlock(128)

        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, x):
        x  = self.stem(x)
        f1 = self.se1(self.s1(x))    # [B, 32,  H/4,  W/4 ]
        f2 = self.se2(self.s2(f1))   # [B, 64,  H/8,  W/8 ]
        f3 = self.se3(self.s3(f2))   # [B, 128, H/16, W/16]
        return f1, f2, f3


# ============================================================================
# Gland Context Module (GCM)
# ============================================================================

class LightSelfAttn(nn.Module):
    """
    Lightweight spatial self-attention at /16 resolution.
    Allows boundary positions to attend to well-defined gland interiors,
    helping complete partially visible crypts at patch edges -- a key
    failure mode in tile-based histopathology segmentation.
    """
    def __init__(self, c, key=24):
        super().__init__()
        self.scale = key ** -0.5
        self.q = nn.Conv2d(c, key, 1, bias=False)
        self.k = nn.Conv2d(c, key, 1, bias=False)
        self.v = nn.Conv2d(c, c,   1, bias=False)
        self.out = nn.Sequential(
            nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        B, C, H, W = x.shape
        q = self.q(x).flatten(2)
        k = self.k(x).flatten(2)
        v = self.v(x).flatten(2)
        a = torch.softmax(torch.bmm(q.transpose(1,2), k) * self.scale, -1)
        return x + self.out(torch.bmm(v, a.transpose(1,2)).view(B, C, H, W))


class GCM(nn.Module):
    """
    Gland Context Module.

    Dual atrous rates capture two diagnostic scales:
      r=2  -> individual crypt level  (~50-80px in a 224px patch)
      r=6  -> gland cluster level     (~150-200px)

    Followed by lightweight self-attention to complete partial glands.
    Residual connection preserves encoder gradients.
    """
    def __init__(self, c=128):
        super().__init__()
        mid = c // 2   # 64ch per branch

        self.compress  = pw(c, mid)
        self.branch_r2 = dw(mid, mid, pad=2, dil=2)
        self.branch_r6 = dw(mid, mid, pad=6, dil=6)
        self.fuse = nn.Sequential(
            nn.Conv2d(mid*2, c, 1, bias=False),
            nn.BatchNorm2d(c), nn.ReLU6(inplace=True))
        self.attn = LightSelfAttn(c, key=24)
        self.proj = nn.Sequential(
            nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        h  = self.compress(x)
        h  = self.fuse(torch.cat([self.branch_r2(h),
                                  self.branch_r6(h)], dim=1))
        h  = self.attn(h)
        return F.relu(self.proj(h) + x, inplace=True)


# ============================================================================
# Feature Pyramid Decoder (FPD)
# ============================================================================

class FPD(nn.Module):
    """
    Top-down Feature Pyramid Decoder with lateral add connections.

    P3 [/16] -> upsample -> + lat(F2) -> refine -> P2 [/8]
    P2 [/8 ] -> upsample -> + lat(F1) -> refine -> P1 [/4]

    Lateral addition (not concat) keeps decoder under 60K params.
    Each refinement is a single DW conv -- cheap but effective.
    Output: out_c channels at /4 resolution.
    """
    def __init__(self, c1=32, c2=64, c3=128, out_c=64):
        super().__init__()
        self.lat3   = pw(c3, out_c)
        self.lat2   = pw(c2, out_c)
        self.lat1   = pw(c1, out_c)
        self.ref2   = dw(out_c, out_c)
        self.ref1   = dw(out_c, out_c)
        self.out    = pw(out_c, out_c)

    def forward(self, f1, f2, f3_ctx):
        p3 = self.lat3(f3_ctx)
        p2 = self.ref2(
            F.interpolate(p3, f2.shape[2:], mode='bilinear', align_corners=False)
            + self.lat2(f2))
        p1 = self.ref1(
            F.interpolate(p2, f1.shape[2:], mode='bilinear', align_corners=False)
            + self.lat1(f1))
        return self.out(p1)   # [B, out_c, H/4, W/4]


# ============================================================================
# Prediction heads
# ============================================================================

class SegHead(nn.Module):
    def __init__(self, in_c=64, num_classes=1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_c, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU6(inplace=True),
            nn.Conv2d(32, num_classes, 1))

    def forward(self, x, sz):
        return torch.sigmoid(
            F.interpolate(self.body(x), sz, mode='bilinear', align_corners=False))


class BoundaryHead(nn.Module):
    """
    Gland-wall detection head. Disrupted walls signal invasive
    adenocarcinoma. Used for auxiliary supervision during training only.
    """
    def __init__(self, in_c=64):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_c, 24, 3, padding=1, bias=False),
            nn.BatchNorm2d(24), nn.ReLU6(inplace=True),
            nn.Conv2d(24, 1, 1))

    def forward(self, x, sz):
        return torch.sigmoid(
            F.interpolate(self.body(x), sz, mode='bilinear', align_corners=False))


# ============================================================================
# student_net  (main model)
# ============================================================================

class student_net(nn.Module):
    """
    HistoPath-Student (1M edition).

    Colorectal cancer H&E segmentation student for EBHI-Seg KD.
    Target params: ~950K  (teacher: 2.2M  ->  ~2.3x compression).

    EBHI-Seg classes (num_disease_classes=6):
      0: Adenocarcinoma    3: Normal
      1: High-grade IN     4: Polyp
      2: Low-grade IN      5: Serrated adenoma

    Parameters
    ----------
    num_channels        : 3
    num_classes         : 1  (binary seg)
    num_disease_classes : 6  (EBHI-Seg)
    pretrained          : kaiming init (no download needed)
    use_mixstyle        : MixStyle stain aug at s1 and s2

    Forward
    -------
    images    : [B, 3, H, W]  ImageNet-normalised
    class_ids : [B]           LongTensor 0-5
    returns   : [B, 1, H, W]  sigmoid mask
    """

    EMBED_DIM = 24   # larger than 415K version for better class conditioning

    def __init__(
        self,
        num_channels        = 3,
        num_classes         = 1,
        num_disease_classes = 6,
        pretrained          = True,
        use_mixstyle        = True,
    ):
        super().__init__()
        self.use_mixstyle = use_mixstyle
        enc_ch = (32, 64, 128)

        # ── Class conditioning ──────────────────────────────────────────
        self.class_embed = nn.Embedding(num_disease_classes, self.EMBED_DIM)
        self.film1 = FiLMBlock(self.EMBED_DIM, enc_ch[0])
        self.film2 = FiLMBlock(self.EMBED_DIM, enc_ch[1])
        self.film3 = FiLMBlock(self.EMBED_DIM, enc_ch[2])

        # ── Stain domain generalisation ─────────────────────────────────
        self.ms1 = MixStyle() if use_mixstyle else nn.Identity()
        self.ms2 = MixStyle() if use_mixstyle else nn.Identity()

        # ── Encoder ─────────────────────────────────────────────────────
        self.encoder = HistoEncoder(in_c=num_channels)

        # ── Bridge ──────────────────────────────────────────────────────
        self.gcm = GCM(c=enc_ch[2])

        # ── Decoder ─────────────────────────────────────────────────────
        self.fpd = FPD(c1=enc_ch[0], c2=enc_ch[1],
                       c3=enc_ch[2], out_c=64)

        # ── Heads ───────────────────────────────────────────────────────
        self.seg_head = SegHead(in_c=64, num_classes=num_classes)
        self.bnd_head = BoundaryHead(in_c=64)

        self._init_heads()

    def _init_heads(self):
        for m in [self.seg_head, self.bnd_head, self.fpd,
                  self.gcm, self.film1, self.film2, self.film3]:
            for l in m.modules():
                if isinstance(l, nn.Conv2d):
                    nn.init.kaiming_normal_(l.weight, nonlinearity='relu')
                elif isinstance(l, nn.BatchNorm2d):
                    nn.init.ones_(l.weight); nn.init.zeros_(l.bias)
                elif isinstance(l, nn.Linear):
                    nn.init.kaiming_normal_(l.weight, nonlinearity='relu')

    def _encode(self, images, class_ids):
        cond       = self.class_embed(class_ids)
        f1, f2, f3 = self.encoder(images)
        f1 = self.film1(self.ms1(f1), cond)
        f2 = self.film2(self.ms2(f2), cond)
        f3 = self.film3(f3, cond)
        return f1, f2, self.gcm(f3)

    def forward(self, images, class_ids):
        f1, f2, f3_ctx = self._encode(images, class_ids)
        dec = self.fpd(f1, f2, f3_ctx)
        return self.seg_head(dec, images.shape[2:])

    def forward_with_boundary(self, images, class_ids):
        """seg + boundary map. Use during KD and standalone training."""
        f1, f2, f3_ctx = self._encode(images, class_ids)
        dec = self.fpd(f1, f2, f3_ctx)
        sz  = images.shape[2:]
        return self.seg_head(dec, sz), self.bnd_head(dec, sz)


# ============================================================================
# Quick self-test
# ============================================================================

if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Device: {device}\n')

    NUM_CLASSES    = 6
    TEACHER_PARAMS = 2_200_511

    model = student_net(
        num_channels=3, num_classes=1,
        num_disease_classes=NUM_CLASSES,
        pretrained=True, use_mixstyle=True,
    ).to(device)

    total = sum(p.numel() for p in model.parameters())
    print(f'Total params      : {total:,}')
    print(f'Approx size       : {total*4/1e6:.2f} MB (FP32)')
    print(f'Teacher params    : {TEACHER_PARAMS:,}')
    print(f'Compression ratio : {TEACHER_PARAMS/total:.2f}x\n')

    mods = [
        ('HistoEncoder',          model.encoder),
        ('GCM (bridge)',          model.gcm),
        ('FPD (decoder)',         model.fpd),
        ('SegHead',               model.seg_head),
        ('BoundaryHead',          model.bnd_head),
        ('FiLM x3 + embedding',   nn.ModuleList([
            model.class_embed, model.film1,
            model.film2, model.film3])),
    ]
    for name, mod in mods:
        n = sum(p.numel() for p in mod.parameters())
        print(f'  {name:<28s}: {n:>8,}')

    imgs = torch.randn(4, 3, 224, 224).to(device)
    cids = torch.randint(0, NUM_CLASSES, (4,)).to(device)

    print('\n-- Forward passes --')
    model.train()
    out = model(imgs, cids)
    print(f'Train  seg  -> {out.shape}  [{out.min():.3f}, {out.max():.3f}]')
    assert out.shape == (4, 1, 224, 224)
    assert 0 <= out.min() and out.max() <= 1

    seg, bnd = model.forward_with_boundary(imgs, cids)
    print(f'Train  bnd  -> {bnd.shape}')

    model.eval()
    with torch.no_grad():
        out2 = model(imgs, cids)
    print(f'Eval   seg  -> {out2.shape}  [{out2.min():.3f}, {out2.max():.3f}]')
    print('\nAll checks passed.')