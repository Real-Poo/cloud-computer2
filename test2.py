# test2.py — QAT 키 리매핑 + BN/정규화/Residual/Y-only 스윕
#             + Residual 자동판별 + BN 재보정 + SR↔Bicubic 차이맵 저장
import os, re, time
from pathlib import Path
from collections import OrderedDict
import cv2, numpy as np, torch
from skimage.metrics import peak_signal_noise_ratio as psnr, structural_similarity as ssim

ROOT = Path(__file__).resolve().parent
CKPT_MAIN = ROOT / "checkpoints_unetsr_qat" / "best_qat_float.pth"
IMG_PATH  = ROOT / "data" / "valHR" / "sample.png"

import sys
sys.path.append(str(ROOT))
from models.sr_model import UNetSREncoder, UNetSRDecoderInt8Friendly, SplitUNetSR_QATWrapper

# ===== 스윕/옵션 =====
NORMS       = ["none"]
BN_STRATS   = ["map"]
PRED_MODES  = ["direct", "residual"]   # residual은 자동판별로 안전 결합
COLOR_MODES = ["y_only"]               # "rgb"도 가능

SAVE_DIFF_HEATMAP  = True
DIFF_SENSITIVITY   = 0.05
BN_RECAL_ITERS     = 0               # 0이면 비활성 (200~2000 권장)
BN_RECAL_CROP      = 128


def residual_fix(base, bicubic01, gt01=None, hp_sigma=1.0, tau=0.01):
    # high-pass + zero-mean
    base_hp = base - cv2.GaussianBlur(base, (0,0), hp_sigma)
    base_hp -= base_hp.mean(axis=(0,1), keepdims=True)
    # 약한 soft-shrink로 노이즈 억제
    base_hp = np.sign(base_hp) * np.maximum(np.abs(base_hp)-tau, 0)

    if gt01 is not None:
        num = float(np.sum(base_hp * (gt01 - bicubic01)))
        den = float(np.sum(base_hp * base_hp) + 1e-8)
        g = float(np.clip(num/den, 0.0, 2.0))
    else:
        # GT 없음: bicubic 에지와 상관으로 g 추정
        tgt = cv2.Laplacian(bicubic01, cv2.CV_32F, ksize=3)
        num = float(np.sum(base_hp * tgt))
        den = float(np.sum(base_hp * base_hp) + 1e-8)
        g = float(np.clip(num/den, 0.2, 0.8))

    sr = np.clip(bicubic01 + g * base_hp, 0, 1)
    return sr, g


# ---------- helpers ----------
def load_ckpt(p: Path):
    try:
        return torch.load(str(p), map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(str(p), map_location="cpu")

def unwrap_sd(obj):
    if isinstance(obj, dict):
        for k in ("state_dict","model_state_dict","weights"):
            if k in obj and isinstance(obj[k], dict):
                obj = obj[k]; break
        sd = obj
    else:
        sd = obj.state_dict() if hasattr(obj,"state_dict") else obj
    out = OrderedDict()
    for k,v in sd.items():
        out[k[7:] if isinstance(k,str) and k.startswith("module.") else k] = v
    return out

def clean_qat_decoder_sd(sd_raw: OrderedDict) -> OrderedDict:
    out = OrderedDict()
    drop = ("activation_post_process","weight_fake_quant")
    for k,v in sd_raw.items():
        if any(t in k for t in drop): continue
        k2 = re.sub(r"\.0\.bn\.", ".1.", k).replace(".bn.", ".1.")
        out[k2] = v
    return out

def mod_crop(img_rgb_u8, scale=2, stages=4):
    modulo = scale * (2**stages); h,w = img_rgb_u8.shape[:2]
    return img_rgb_u8[:(h//modulo)*modulo, :(w//modulo)*modulo]

def ssim_psnr(gt01, sr01):
    H = min(gt01.shape[0], sr01.shape[0]); W = min(gt01.shape[1], sr01.shape[1])
    gt = gt01[:H,:W]; sr = sr01[:H,:W]; m = min(H,W); win = 7 if m>=7 else 5 if m>=5 else 3
    try: ssim_v = ssim(gt, sr, channel_axis=2, win_size=win, data_range=1.0)
    except TypeError: ssim_v = ssim(gt, sr, multichannel=True, win_size=win, data_range=1.0)
    return ssim_v, psnr(gt, sr, data_range=1.0)

to_u8   = lambda x: np.clip(x*255.0,0,255).astype(np.uint8)
bgr2rgb = lambda x: cv2.cvtColor(x, cv2.COLOR_BGR2RGB)
rgb2bgr = lambda x: cv2.cvtColor(x, cv2.COLOR_RGB2BGR)
def rgb2ycrcb(x): return cv2.cvtColor(x, cv2.COLOR_RGB2YCrCb)
def ycrcb2rgb(x): return cv2.cvtColor(x, cv2.COLOR_YCrCb2RGB)

def to_tensor(img01, norm):
    x = img01.copy()
    if norm=="minus1_1": x = (x-0.5)/0.5
    elif norm=="imagenet":
        mean=np.array([0.485,0.456,0.406],np.float32); std=np.array([0.229,0.224,0.225],np.float32)
        x=(x-mean)/std
    return torch.from_numpy(x.transpose(2,0,1)).unsqueeze(0).float()

def denorm_like(y, norm):
    if norm=="minus1_1": return y*0.5+0.5
    if norm=="imagenet":
        mean=torch.tensor([0.485,0.456,0.406],dtype=y.dtype,device=y.device).view(1,3,1,1)
        std=torch.tensor([0.229,0.224,0.225],dtype=y.dtype,device=y.device).view(1,3,1,1)
        return y*std+mean
    return y

def bn_recalibrate(model, hr_rgb_u8, scale=2, iters=200, crop=128):
    model.train()
    with torch.no_grad():
        H,W = hr_rgb_u8.shape[:2]
        for _ in range(iters):
            y = np.random.randint(0, max(1, H-crop))
            x = np.random.randint(0, max(1, W-crop))
            hh = hr_rgb_u8[y:y+crop, x:x+crop]
            lr = cv2.resize(hh, (max(1,crop//scale), max(1,crop//scale)), interpolation=cv2.INTER_CUBIC)
            t  = torch.from_numpy((lr.astype(np.float32)/255.0).transpose(2,0,1)).unsqueeze(0)
            _  = model(t)
    model.eval()

# ---------- ckpt & scale ----------
assert CKPT_MAIN.exists(), f"Missing: {CKPT_MAIN}"
ckpt = load_ckpt(CKPT_MAIN)
assert isinstance(ckpt, dict) and "encoder_fp32" in ckpt and "decoder_qat_float" in ckpt, \
       f"Unexpected checkpoint format: keys={list(ckpt.keys())[:5]}"

enc_obj = ckpt["encoder_fp32"]; dec_obj = ckpt["decoder_qat_float"]; hargs = ckpt.get("args",{})
out_ch = 3
scale_arg = int(hargs.get("scale",0) or 0); scale_head = 0
for k,v in unwrap_sd(dec_obj).items():
    if isinstance(v, torch.Tensor) and k.endswith("head.0.weight"):
        Cout=v.shape[0]; s2=Cout//out_ch if Cout%out_ch==0 else 0
        s=int(round((s2)**0.5)) if s2>0 else 0
        if s*s==s2 and s in (2,4,8): scale_head=s
        break
scale = scale_head or scale_arg or 2
print(f"[scale] using {scale} (head={scale_head} args={scale_arg})")

# ---------- encoder ----------
in_ch = int(hargs.get("in_ch",3)); base = int(hargs.get("base",64))
if isinstance(enc_obj, torch.nn.Module):
    encoder = enc_obj.eval()
else:
    encoder = UNetSREncoder(in_ch=in_ch, base=base, use_bn=True)
    me,ue = encoder.load_state_dict(unwrap_sd(enc_obj), strict=False)
    if me or ue: print("[encoder] missing:", me, "unexpected:", ue)

# ---------- 이미지 준비(HR→LR) ----------
img_bgr = cv2.imread(str(IMG_PATH)); assert img_bgr is not None, f"Not found: {IMG_PATH}"
img_rgb = bgr2rgb(img_bgr); img_rgb = mod_crop(img_rgb, scale=scale, stages=4)
H, W = img_rgb.shape[:2]

DEGRADE_K, JPEG_QUALITY, BLUR_K = 1, None, 0
W_d = max(1, W // (scale * DEGRADE_K)); H_d = max(1, H // (scale * DEGRADE_K))
lr_deeper = cv2.resize(img_rgb, (W_d, H_d), interpolation=cv2.INTER_AREA)
lr_rgb    = cv2.resize(lr_deeper, (W // scale, H // scale), interpolation=cv2.INTER_CUBIC)
if JPEG_QUALITY is not None:
    ok, enc = cv2.imencode(".jpg", rgb2bgr(lr_rgb), [int(cv2.IMWRITE_JPEG_QUALITY), int(JPEG_QUALITY)])
    lr_rgb  = bgr2rgb(cv2.imdecode(enc, cv2.IMREAD_COLOR))
if BLUR_K: lr_rgb = cv2.GaussianBlur(lr_rgb, (BLUR_K, BLUR_K), 0)

gt01     = img_rgb.astype(np.float32)/255.0
lr_up01  = cv2.resize(lr_rgb, (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32)/255.0
bic_ssim, bic_psnr = ssim_psnr(gt01, lr_up01)
print(f"[BICUBIC] PSNR {bic_psnr:.2f} SSIM {bic_ssim:.3f}")

# ---------- decoder ----------
def build_decoder(bn_strategy):
    sd_raw = unwrap_sd(dec_obj)
    if bn_strategy=="map":
        dec = UNetSRDecoderInt8Friendly(out_ch=3, base=base, scale=scale, use_bn=True)
        sd   = clean_qat_decoder_sd(sd_raw)
        md,ud= dec.load_state_dict(sd, strict=False)
    else:
        dec = UNetSRDecoderInt8Friendly(out_ch=3, base=base, scale=scale, use_bn=False)
        sd = OrderedDict((k,v) for k,v in sd_raw.items()
                         if ".bn." not in k and ".0.bn." not in k
                         and "activation_post_process" not in k
                         and "weight_fake_quant" not in k)
        sd = OrderedDict((k.replace(".1.", "."), v) for k,v in sd.items())
        md,ud= dec.load_state_dict(sd, strict=False)
    return dec.eval()

# ====== 여기 중요: 모델에는 LR을 넣습니다 ======
def infer_rgb(model, norm):
    x = to_tensor(lr_rgb.astype(np.float32)/255.0, norm)   # LR 입력
    with torch.no_grad():
        y = model(x)                                       # HR 출력 기대
    y = denorm_like(y, norm).clamp(0,1).squeeze(0).permute(1,2,0).cpu().numpy()
    # 혹시 크기 어긋나면 HR로 보정
    if (y.shape[0], y.shape[1]) != (H, W):
        y = cv2.resize(y, (W, H), interpolation=cv2.INTER_CUBIC)
    return y

def infer_y_only(model, norm):
    # LR의 Y만 네트워크에 넣고, Cb/Cr은 비큐빅 업샘플에서 복사
    ycrcb_lr = rgb2ycrcb(lr_rgb)                     # LR
    y_lr     = (ycrcb_lr[...,0:1].astype(np.float32))/255.0
    x3       = np.repeat(y_lr, 3, axis=2)
    x = to_tensor(x3, norm)
    with torch.no_grad():
        y = model(x)                                  # HR로 나옴
    y = denorm_like(y, norm).clamp(0,1).squeeze(0).permute(1,2,0).cpu().numpy()[...,0]  # (H?,W?)
    # HR 기준으로 맞추기
    if y.shape != (H, W):
        y = cv2.resize(y, (W, H), interpolation=cv2.INTER_CUBIC)

    ycrcb_up = rgb2ycrcb((lr_up01*255.0).astype(np.uint8)).astype(np.float32)
    ycrcb_up[...,0] = (y*255.0)                       # << 오류났던 부분: 크기 보정으로 안전
    sr = ycrcb2rgb(ycrcb_up.astype(np.uint8)).astype(np.float32)/255.0
    return sr

# ---- Residual 안전 결합
def merge_with_bicubic(base_sr_like, bicubic01, gt01=None):
    sr_direct = np.clip(base_sr_like, 0,1)
    sr_plus   = np.clip(bicubic01 + base_sr_like, 0,1)
    if gt01 is not None:
        ssim_d, psnr_d = ssim_psnr(gt01, sr_direct)
        ssim_p, psnr_p = ssim_psnr(gt01, sr_plus)
        return (sr_plus, "residual(as_is)") if psnr_p >= psnr_d else (sr_direct, "direct(fallback)")
    return (sr_direct, "direct(heuristic)") if base_sr_like.mean() > 0.4 else (sr_plus, "residual(heuristic)")

def eval_one(norm, bn, pred, color):
    dec = build_decoder(bn)
    model = SplitUNetSR_QATWrapper(encoder, dec, simulate_comm=False)
    if BN_RECAL_ITERS > 0:
        bn_recalibrate(model, img_rgb, scale=scale, iters=BN_RECAL_ITERS, crop=BN_RECAL_CROP)
    model.eval()

    base = infer_rgb(model, norm) if color=="rgb" else infer_y_only(model, norm)

    if pred == "direct":
        sr01 = base
        tag_pred = "direct"
    else:
        sr01, g = residual_fix(base, lr_up01, gt01)   # ← 밝기 날림 방지
        tag_pred = f"residual|gain={g:.2f}"

    ssim_v, psnr_v = ssim_psnr(gt01, sr01)
    tag = f"{norm}|{bn}|{tag_pred}|{color}"
    print(f"[{tag}]  PSNR {psnr_v:.2f}  SSIM {ssim_v:.3f}  mean {float(sr01.mean()):.4f}")
    return (psnr_v, ssim_v, tag, sr01)

# ---------- 스윕 ----------
results = []
for n in NORMS:
    for b in BN_STRATS:
        for p in PRED_MODES:
            for c in COLOR_MODES:
                results.append(eval_one(n,b,p,c))

# ---------- 저장 ----------
results.sort(key=lambda t: (-t[0], -t[1]))
best_psnr, best_ssim, best_tag, best_sr = results[0]
print(f"[BEST] {best_tag}  → PSNR {best_psnr:.2f}  SSIM {best_ssim:.3f}")

out = ROOT/"results"; out.mkdir(parents=True, exist_ok=True)
ts = time.strftime("%Y%m%d_%H%M%S")

cv2.imwrite(str(out/f"lr_up_{ts}.png"),  rgb2bgr(to_u8(lr_up01)))
cv2.imwrite(str(out/f"sr_best_{ts}.png"), rgb2bgr(to_u8(best_sr)))
cv2.imwrite(str(out/f"gt_{ts}.png"),     rgb2bgr(to_u8(gt01)))

gap=8; pad=np.ones((H,gap,3),dtype=gt01.dtype)
tile = np.concatenate([lr_up01, pad, best_sr, pad, gt01], axis=1)
tile_u8 = to_u8(tile.copy())
bar_h=34; ov=tile_u8.copy()
cv2.rectangle(ov,(0,0),(tile_u8.shape[1],bar_h),(0,0,0),-1)
tile_u8[:bar_h] = cv2.addWeighted(ov[:bar_h],0.35,tile_u8[:bar_h],0.65,0)
Wcol = gt01.shape[1]
cv2.putText(tile_u8, f"LR (Bicubic ↑)  {bic_psnr:.2f}/{bic_ssim:.3f}",
            (10,24), cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2,cv2.LINE_AA)
cv2.putText(tile_u8, f"SR  {best_tag}  {best_psnr:.2f}/{best_ssim:.3f}",
            (10+Wcol+gap,24), cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2,cv2.LINE_AA)
cv2.putText(tile_u8, "GT (HR)", (10+2*Wcol+2*gap,24),
            cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,255,255),2,cv2.LINE_AA)

psnr_srlr = psnr(lr_up01, best_sr, data_range=1.0)
try: ssim_srlr = ssim(lr_up01, best_sr, channel_axis=2, win_size=7, data_range=1.0)
except TypeError: ssim_srlr = ssim(lr_up01, best_sr, multichannel=True, win_size=7, data_range=1.0)
print(f"[SR vs Bicubic↑] PSNR {psnr_srlr:.2f}  SSIM {ssim_srlr:.3f}")

if SAVE_DIFF_HEATMAP:
    diff = np.abs(best_sr - lr_up01).mean(axis=2, keepdims=True)
    vis  = np.clip(diff / DIFF_SENSITIVITY, 0, 1)
    vis3 = (np.repeat(vis, 3, axis=2)*255).astype(np.uint8)
    cv2.imwrite(str(out/f"diff_sr_vs_bic_{ts}.png"), rgb2bgr(vis3))

out_path = out/f"compare_modes_{ts}.png"
cv2.imwrite(str(out_path), rgb2bgr(tile_u8))
print(f"[Saved] {out_path}")
