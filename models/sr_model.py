# model.py
import zlib
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------- U-Net blocks ----------------
def C2d(in_ch, out_ch, k=3, s=1, p=1, bias=True, use_bn=True):
    layers = [nn.Conv2d(in_ch, out_ch, k, s, p, bias=bias)]
    if use_bn:
        layers.append(nn.BatchNorm2d(out_ch))
    layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class UNetSREncoder(nn.Module):
    """FP32 Encoder + Bottleneck"""
    def __init__(self, in_ch=3, base=64, use_bn=True):
        super().__init__()
        self.e1_1 = C2d(in_ch, base, use_bn=use_bn)
        self.e1_2 = C2d(base, base, use_bn=use_bn)
        self.pool1 = nn.MaxPool2d(2)

        self.e2_1 = C2d(base, base*2, use_bn=use_bn)
        self.e2_2 = C2d(base*2, base*2, use_bn=use_bn)
        self.pool2 = nn.MaxPool2d(2)

        self.e3_1 = C2d(base*2, base*4, use_bn=use_bn)
        self.e3_2 = C2d(base*4, base*4, use_bn=use_bn)
        self.pool3 = nn.MaxPool2d(2)

        self.e4_1 = C2d(base*4, base*8, use_bn=use_bn)
        self.e4_2 = C2d(base*8, base*8, use_bn=use_bn)
        self.pool4 = nn.MaxPool2d(2)

        self.bottleneck = C2d(base*8, base*16, use_bn=use_bn)

    @staticmethod
    def _match(x, ref):
        if x.shape[-2:] != ref.shape[-2:]:
            x = F.interpolate(x, size=ref.shape[-2:], mode='bilinear', align_corners=False)
        return x

    def forward(self, x):
        e1_1 = self.e1_1(x)
        e1_2 = self.e1_2(e1_1)
        p1   = self.pool1(e1_2)

        e2_1 = self.e2_1(p1)
        e2_2 = self.e2_2(e2_1)
        p2   = self.pool2(e2_2)

        e3_1 = self.e3_1(p2)
        e3_2 = self.e3_2(e3_1)
        p3   = self.pool3(e3_2)

        e4_1 = self.e4_1(p3)
        e4_2 = self.e4_2(e4_1)
        p4   = self.pool4(e4_2)

        b = self.bottleneck(p4)
        return b, (e4_2, e3_2, e2_2, e1_2)


class UNetSRDecoderInt8Friendly(nn.Module):
    """
    INT8-friendly Decoder (QAT 대상)
    - Skip Connection은 SplitUNetSR_QATWrapper에서 압축되어 들어옴 (채널 수 수정됨)
    """
    def __init__(self, out_ch=3, base=64, scale=2, use_bn=True):
        super().__init__()
        assert scale in (2, 4)
        self.scale = scale
        
        # Skip Connection 채널 압축 결과를 반영하여 입력 채널 수를 수정
        # base*8 (s4) -> 16채널 압축 가정
        self.up4 = nn.Upsample(scale_factor=2, mode='nearest')
        self.d4_2 = C2d(base*16 + 16, base*8, use_bn=use_bn) 
        self.d4_1 = C2d(base*8, base*4, use_bn=use_bn)

        # base*4 (s3) -> 16채널 압축 가정
        self.up3 = nn.Upsample(scale_factor=2, mode='nearest')
        self.d3_2 = C2d(base*4 + 16, base*4, use_bn=use_bn)  
        self.d3_1 = C2d(base*4, base*2, use_bn=use_bn)

        # base*2 (s2) -> 8채널 압축 가정
        self.up2 = nn.Upsample(scale_factor=2, mode='nearest')
        self.d2_2 = C2d(base*2 + 8, base*2, use_bn=use_bn)   
        self.d2_1 = C2d(base*2, base, use_bn=use_bn)

        # base (s1) -> 8채널 압축 가정
        self.up1 = nn.Upsample(scale_factor=2, mode='nearest')
        self.d1_2 = C2d(base + 8, base, use_bn=use_bn)       
        self.d1_1 = C2d(base, base, use_bn=use_bn)
        
        # 압축 모듈은 SplitUNetSR_QATWrapper로 이동했음

        self.head = nn.Sequential(
            nn.Conv2d(base, out_ch * (scale ** 2), kernel_size=1, stride=1, padding=0, bias=True),
            nn.PixelShuffle(scale)
        )

    @staticmethod
    def _match(x, ref):
        if x.shape[-2:] != ref.shape[-2:]:
            x = F.interpolate(x, size=ref.shape[-2:], mode='bilinear', align_corners=False)
        return x

    def forward(self, b, s4, s3, s2, s1):
        # Skip Feature Map은 이미 압축되어 들어왔음
        u4 = self.up4(b);  u4 = self._match(u4, s4)
        d4 = self.d4_2(torch.cat([u4, s4], dim=1))
        d4 = self.d4_1(d4)

        u3 = self.up3(d4); u3 = self._match(u3, s3)
        d3 = self.d3_2(torch.cat([u3, s3], dim=1))
        d3 = self.d3_1(d3)

        u2 = self.up2(d3); u2 = self._match(u2, s2)
        d2 = self.d2_2(torch.cat([u2, s2], dim=1))
        d2 = self.d2_1(d2)

        u1 = self.up1(d2); u1 = self._match(u1, s1)
        d1 = self.d1_2(torch.cat([u1, s1], dim=1))
        d1 = self.d1_1(d1)

        sr = self.head(d1)
        return sr


# --------------- Skip/Bottleneck compression (simulating comm) ---------------
class Int8Compressor:
    """Per-tensor affine int8 quantization + zlib 압축(바이트 수 측정)"""
    @staticmethod
    def quantize_per_tensor(x: torch.Tensor):
        x_cpu = x.detach().float().cpu()
        x_min = float(x_cpu.min())
        x_max = float(x_cpu.max())
        if x_max == x_min:
            scale, zp = 1.0, 0
            q = torch.zeros_like(x_cpu, dtype=torch.int8)
        else:
            qmin, qmax = -128, 127
            scale = (x_max - x_min) / (qmax - qmin)
            zp = int(round(qmin - x_min / scale))
            q = torch.clamp((x_cpu / scale + zp).round(), qmin, qmax).to(torch.int8)
        return q, float(scale), int(zp)

    @staticmethod
    def dequantize_per_tensor(q: torch.Tensor, scale: float, zp: int):
        return (q.float() - zp) * scale

    @staticmethod
    def compress_bytes(q: torch.Tensor) -> bytes:
        raw = q.cpu().numpy().tobytes()
        return zlib.compress(raw, level=6)

    @staticmethod
    def qdq_and_size(x: torch.Tensor):
        q, s, z = Int8Compressor.quantize_per_tensor(x)
        payload = Int8Compressor.compress_bytes(q)
        x_hat = Int8Compressor.dequantize_per_tensor(q, s, z).to(x.device)
        return x_hat, len(payload)


class SkipCompressor(nn.Module):
    """1x1 Conv를 이용한 채널 축소 모듈"""
    def __init__(self, in_channels, out_channels, use_bn=True):
        super().__init__()
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=True)]
        if use_bn:
            layers.append(nn.BatchNorm2d(out_channels))
        # QAT 안정성을 위해 ReLU 사용
        layers.append(nn.ReLU(inplace=True)) 
        self.compress = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.compress(x)


# --------------- Train-time wrapper (Encoder FP32 + Decoder QAT) ---------------
class SplitUNetSR_QATWrapper(nn.Module):
    """
    - Encoder 출력에 SkipCompressor 적용 후 통신 시뮬레이션
    """
    def __init__(self, encoder_fp32: UNetSREncoder, decoder_qat: nn.Module, simulate_comm=True, base=64, use_bn=True):
        super().__init__()
        self.encoder = encoder_fp32
        self.decoder = decoder_qat
        self.sim_comm = simulate_comm
        self.register_buffer("avg_bytes_per_image", torch.zeros(1))
        self._n_images = 0
        
        # Skip Compressor 모듈을 래퍼에 정의 (Encoder 출력에 바로 적용하기 위함)
        self.s4_comp = SkipCompressor(base*8, 16, use_bn=use_bn) 
        self.s3_comp = SkipCompressor(base*4, 16, use_bn=use_bn)
        self.s2_comp = SkipCompressor(base*2, 8, use_bn=use_bn)
        self.s1_comp = SkipCompressor(base, 8, use_bn=use_bn)


    def forward(self, x):
        # 1. 인코더 실행 (FP32)
        b, (s4, s3, s2, s1) = self.encoder(x)
        
        # 2. Skip Feature Map 압축 (Encoder -> 통신)
        s4_comp = self.s4_comp(s4)
        s3_comp = self.s3_comp(s3)
        s2_comp = self.s2_comp(s2)
        s1_comp = self.s1_comp(s1)

        bytes_total = 0
        
        if self.sim_comm:
            # 3. 압축된 특징 맵을 대상으로 통신 시뮬레이션 및 바이트 계산
            # Bottleneck (b)는 압축 모듈을 거치지 않으므로 원본 b 사용
            b_qdq, sz_b = Int8Compressor.qdq_and_size(b) 
            
            s4_qdq, sz_s4 = Int8Compressor.qdq_and_size(s4_comp)
            s3_qdq, sz_s3 = Int8Compressor.qdq_and_size(s3_comp)
            s2_qdq, sz_s2 = Int8Compressor.qdq_and_size(s2_comp)
            s1_qdq, sz_s1 = Int8Compressor.qdq_and_size(s1_comp)
            
            bytes_total = sz_b + sz_s4 + sz_s3 + sz_s2 + sz_s1
            
            # Decoder로 전달할 텐서 업데이트
            b_out, s4_out, s3_out, s2_out, s1_out = b_qdq, s4_qdq, s3_qdq, s2_qdq, s1_qdq
            
            with torch.no_grad():
                self._n_images += x.shape[0]
                self.avg_bytes_per_image[0] = (self.avg_bytes_per_image[0]*(self._n_images-1) + bytes_total/x.shape[0]) / self._n_images
        else:
            # 시뮬레이션 하지 않을 경우 압축된 텐서를 그대로 전달 (압축 모듈은 학습에 포함)
            b_out, s4_out, s3_out, s2_out, s1_out = b, s4_comp, s3_comp, s2_comp, s1_comp

        # 4. 압축/시뮬레이션을 거친 텐서를 Decoder로 전달
        sr = self.decoder(b_out, s4_out, s3_out, s2_out, s1_out)
        return sr


__all__ = [
    "UNetSREncoder",
    "UNetSRDecoderInt8Friendly",
    "SplitUNetSR_QATWrapper",
    "Int8Compressor",
    "SkipCompressor",
]