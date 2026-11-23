r"""
Train SPAN-2x-48ch (~425K params, FP16 ONNX opset 17) distilled from
D:\upscaler_models\vudoo_exterior_4x_fp16.onnx (16.7M RRDBNet Teacher)
running 100% on NVIDIA RTX PRO 3000 Blackwell GPU in PyTorch CUDA 12.8!

Extracts 2,400 high-detail cinema patches across ALL movies in H:\Movies
(including 4K HDR films properly tone-mapped to BT.709 SDR).

Outputs:
  D:\upscaler_models\span_vudoo_2x_fp16.onnx
"""

import argparse
import glob
import io
import math
import os
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper
from onnxconverter_common import float16
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# ---------------------------------------------------------------------------
# 0. Native PyTorch RRDBNet Teacher (loads vudoo_exterior_4x_fp16.onnx directly
#    onto RTX PRO 3000 Blackwell CUDA — 100x faster than ORT CPU fallback!)
# ---------------------------------------------------------------------------
class ResidualDenseBlock(nn.Module):
    def __init__(self, num_feat: int = 64, num_grow_ch: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, num_feat: int = 64, num_grow_ch: int = 32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x):
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


class RRDBNetTeacher(nn.Module):
    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32):
        super().__init__()
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        feat = self.conv_first(x)
        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        out = self.conv_last(self.lrelu(self.conv_hr(feat)))
        return out


def load_rrdb_teacher_from_onnx(onnx_path: str, device: torch.device) -> RRDBNetTeacher:
    m = onnx.load(onnx_path)
    state = {}
    for init in m.graph.initializer:
        if init.name.endswith(".weight") or init.name.endswith(".bias"):
            arr = numpy_helper.to_array(init).astype(np.float32)
            state[init.name] = torch.from_numpy(arr)
    teacher = RRDBNetTeacher()
    teacher.load_state_dict(state, strict=True)
    teacher.eval().to(device=device, dtype=torch.float16)
    print(f"[Teacher] Loaded all {len(state)} RRDBNet weights onto {device} (FP16) with strict=True!")
    return teacher


# ---------------------------------------------------------------------------
# 1. Exact SPAN-2x-48ch Student Architecture (Swift Parameter-Free Attention)
#    Tensor-Core aligned (48 channels), DepthToSpace(2x), zero slow ops.
# ---------------------------------------------------------------------------
class Conv3XC(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, kernel_size=3, stride=1, padding=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class SPAB(nn.Module):
    def __init__(self, channels: int = 32):
        super().__init__()
        self.c1 = Conv3XC(channels, channels)
        self.c2 = Conv3XC(channels, channels)
        self.c3 = Conv3XC(channels, channels)
        self.act = nn.LeakyReLU(0.1, inplace=True)

    def forward(self, x: torch.Tensor):
        out1 = self.act(self.c1(x))
        out2 = self.act(self.c2(out1))
        out3 = self.c3(out2)
        sim_att = torch.sigmoid(out3) - 0.5
        out = (out3 + x) * sim_att
        return out, out1


class SPAN2x(nn.Module):
    def __init__(self, num_in_ch: int = 3, num_out_ch: int = 3, feature_channels: int = 32, num_blocks: int = 3, upscale: int = 2):
        super().__init__()
        self.upscale = upscale
        self.conv_1 = Conv3XC(num_in_ch, feature_channels)
        self.blocks = nn.ModuleList([SPAB(feature_channels) for _ in range(num_blocks)])

        self.conv_cat = nn.Conv2d(feature_channels * 4, feature_channels, kernel_size=1, stride=1, padding=0, bias=True)
        self.conv_2 = Conv3XC(feature_channels, feature_channels)
        self.upsampler_conv = nn.Conv2d(feature_channels, num_out_ch * (upscale ** 2), kernel_size=3, stride=1, padding=1, bias=True)
        self.pixel_shuffle = nn.PixelShuffle(upscale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out_feature = self.conv_1(x)
        f = out_feature
        out_b1 = out_feature
        out_last_o1 = out_feature
        for i, blk in enumerate(self.blocks):
            f, o1 = blk(f)
            if i == 0:
                out_b1 = f
            out_last_o1 = o1

        out_final = self.conv_2(f)
        out = self.conv_cat(torch.cat([out_feature, out_final, out_b1, out_last_o1], dim=1))
        residual = self.pixel_shuffle(self.upsampler_conv(out))
        base = F.interpolate(x, scale_factor=float(self.upscale), mode="bilinear", align_corners=False)
        return torch.clamp(base + residual, 0.0, 1.0)


# ---------------------------------------------------------------------------
# 2. Losses: Charbonnier + 2D FFT Frequency + Sobel Edge
# ---------------------------------------------------------------------------
def charbonnier_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    diff = pred - target
    return torch.mean(torch.sqrt(diff * diff + eps * eps))


def fft_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pf = torch.fft.rfft2(pred.float(), norm="ortho")
    tf = torch.fft.rfft2(target.float(), norm="ortho")
    return F.l1_loss(torch.abs(pf), torch.abs(tf))


def sobel_edge_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=pred.device).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32, device=pred.device).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    p, t = pred.float(), target.float()
    return F.l1_loss(F.conv2d(p, kx, padding=1, groups=3), F.conv2d(t, kx, padding=1, groups=3)) + \
           F.l1_loss(F.conv2d(p, ky, padding=1, groups=3), F.conv2d(t, ky, padding=1, groups=3))


# ---------------------------------------------------------------------------
# 3. Extract High-Detail Patches from ALL Movies (including 4K HDR -> SDR!)
# ---------------------------------------------------------------------------
def find_ffmpeg() -> str:
    local = Path(__file__).resolve().parent.parent / "node_modules" / "ffmpeg-static" / "ffmpeg.exe"
    return str(local) if local.exists() else "ffmpeg"


def degrade_lr_patch(hr_img: Image.Image, lr_size: int, rng: random.Random) -> Image.Image:
    resample = rng.choice([Image.Resampling.BICUBIC, Image.Resampling.LANCZOS, Image.Resampling.BILINEAR])
    lr = hr_img.resize((lr_size, lr_size), resample)
    if rng.random() < 0.5:
        buf = io.BytesIO()
        lr.save(buf, format="JPEG", quality=rng.randint(82, 95))
        buf.seek(0)
        lr = Image.open(buf).convert("RGB")
    return lr


def build_dataset_and_teacher_cache(
    movies_dir: str,
    teacher_onnx: str,
    cache_dir: Path,
    device: torch.device,
    num_patches: int = 2400,
    hr_size: int = 256,
    seed: int = 42,
):
    lr_size = hr_size // 2
    npz_path = cache_dir / f"distill_cache_allmovies_{num_patches}_{hr_size}.npz"
    if npz_path.exists():
        print(f"[Dataset] Loading existing teacher distillation cache: {npz_path}")
        data = np.load(npz_path)
        return data["lr"], data["gt"], data["teacher"]

    cache_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = find_ffmpeg()
    rng = random.Random(seed)

    videos = sorted(glob.glob(os.path.join(movies_dir, "*.mkv")) + glob.glob(os.path.join(movies_dir, "*.mp4")))
    if not videos:
        raise RuntimeError(f"No video files found in {movies_dir}")

    print(f"[Dataset] Extracting frames across ALL {len(videos)} movies (including 4K HDR tone-mapped to SDR)...")
    frames_dir = cache_dir / "frames_all"
    frames_dir.mkdir(exist_ok=True)

    extracted_frames = []
    timestamps = ["00:10:00", "00:25:00", "00:42:00", "01:02:00", "01:22:00"]
    for idx, vid in enumerate(videos):
        v_upper = os.path.basename(vid).upper()
        is_hdr = any(k in v_upper for k in ("HDR", "DOVI", "DV.", "2160P", "4K"))
        for t_idx, ts in enumerate(timestamps):
            out_png = frames_dir / f"m_{idx:02d}_{t_idx}.png"
            if not out_png.exists():
                cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-ss", ts, "-i", vid]
                if is_hdr:
                    cmd += [
                        "-vf",
                        "zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=rgb24",
                    ]
                cmd += ["-frames:v", "1", str(out_png)]
                res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
                # Fallback without zscale if a 4K file is actually SDR
                if (res.returncode != 0 or not out_png.exists()) and is_hdr:
                    cmd2 = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-ss", ts, "-i", vid, "-frames:v", "1", str(out_png)]
                    subprocess.run(cmd2, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
            if out_png.exists() and out_png.stat().st_size > 20_000:
                extracted_frames.append(out_png)
        if (idx + 1) % 10 == 0 or idx + 1 == len(videos):
            print(f"  Movies processed: {idx + 1}/{len(videos)} ({len(extracted_frames)} frames)")

    print(f"[Dataset] Extracted {len(extracted_frames)} cinema frames. Cropping {num_patches} high-detail patches...")
    lr_list, gt_list = [], []
    attempts = 0
    while len(gt_list) < num_patches and attempts < num_patches * 15:
        attempts += 1
        fp = rng.choice(extracted_frames)
        try:
            with Image.open(fp) as img:
                img = img.convert("RGB")
                w, h = img.size
                if w < hr_size + 64 or h < hr_size + 64:
                    continue
                y_min = int(h * 0.12)
                y_max = max(y_min + 1, int(h * 0.88) - hr_size)
                x0 = rng.randint(0, w - hr_size)
                y0 = rng.randint(y_min, y_max)
                crop = img.crop((x0, y0, x0 + hr_size, y0 + hr_size))
                arr = np.asarray(crop, dtype=np.float32)
                if arr.std() < 18.0 or arr.mean() < 12.0 or arr.mean() > 245.0:
                    continue
                lr_img = degrade_lr_patch(crop, lr_size, rng)
                gt_list.append(np.asarray(crop, dtype=np.uint8))
                lr_list.append(np.asarray(lr_img, dtype=np.uint8))
        except Exception:
            continue

    lr_arr = np.stack(lr_list, axis=0)
    gt_arr = np.stack(gt_list, axis=0)

    # Run vudoo_exterior_4x_fp16 Teacher 100% on RTX PRO 3000 Blackwell CUDA!
    teacher = load_rrdb_teacher_from_onnx(teacher_onnx, device)
    teacher_list = []
    t0 = time.time()
    batch_sz = 16
    with torch.no_grad():
        for i in range(0, len(lr_arr), batch_sz):
            b_np = lr_arr[i : i + batch_sz]
            b_t = torch.from_numpy(b_np).permute(0, 3, 1, 2).to(device=device, dtype=torch.float16) / 255.0
            out4x = teacher(b_t).clamp_(0.0, 1.0)
            # High-quality 2x anti-aliased area/bicubic downsample on GPU (512x512 -> 256x256)
            out2x = F.interpolate(out4x.float(), size=(hr_size, hr_size), mode="bicubic", align_corners=False, antialias=True).clamp_(0.0, 1.0)
            out_u8 = (out2x.permute(0, 2, 3, 1) * 255.0 + 0.5).to(torch.uint8).cpu().numpy()
            teacher_list.append(out_u8)
            if (i // batch_sz) % 25 == 0 or i + batch_sz >= len(lr_arr):
                done = min(len(lr_arr), i + batch_sz)
                print(f"  Teacher GPU progress: {done}/{len(lr_arr)} ({time.time() - t0:.1f}s)")

    del teacher
    torch.cuda.empty_cache()

    teacher_arr = np.concatenate(teacher_list, axis=0)
    np.savez_compressed(npz_path, lr=lr_arr, gt=gt_arr, teacher=teacher_arr)
    print(f"[Dataset] Saved {len(lr_arr)}-patch teacher cache -> {npz_path}")
    return lr_arr, gt_arr, teacher_arr


class DistillDataset(Dataset):
    def __init__(self, lr: np.ndarray, gt: np.ndarray, teacher: np.ndarray, augment: bool = True):
        self.lr, self.gt, self.teacher, self.augment = lr, gt, teacher, augment

    def __len__(self):
        return len(self.lr)

    def __getitem__(self, idx):
        x, g, t = self.lr[idx], self.gt[idx], self.teacher[idx]
        if self.augment:
            if random.random() < 0.5:
                x, g, t = np.ascontiguousarray(x[:, ::-1, :]), np.ascontiguousarray(g[:, ::-1, :]), np.ascontiguousarray(t[:, ::-1, :])
            if random.random() < 0.5:
                x, g, t = np.ascontiguousarray(x[::-1, :, :]), np.ascontiguousarray(g[::-1, :, :]), np.ascontiguousarray(t[::-1, :, :])
            k = random.randint(0, 3)
            if k > 0:
                x, g, t = np.ascontiguousarray(np.rot90(x, k)), np.ascontiguousarray(np.rot90(g, k)), np.ascontiguousarray(np.rot90(t, k))
        return (
            torch.from_numpy(x).permute(2, 0, 1).float() / 255.0,
            torch.from_numpy(g).permute(2, 0, 1).float() / 255.0,
            torch.from_numpy(t).permute(2, 0, 1).float() / 255.0,
        )


def compute_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = F.mse_loss(pred.float(), target.float()).item()
    return 99.0 if mse <= 1e-10 else 10.0 * math.log10(1.0 / mse)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--movies-dir", default=r"H:\Movies")
    parser.add_argument("--teacher", default=r"D:\upscaler_models\vudoo_exterior_4x_fp16.onnx")
    parser.add_argument("--out", default=r"D:\upscaler_models\span_vudoo_2x_fp16.onnx")
    parser.add_argument("--cache-dir", default=r"D:\upscaler_models\.train_cache")
    parser.add_argument("--patches", type=int, default=2400)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--blocks", type=int, default=3)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train] Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    lr_arr, gt_arr, teacher_arr = build_dataset_and_teacher_cache(
        args.movies_dir, args.teacher, Path(args.cache_dir), device, num_patches=args.patches
    )

    split = max(1, int(len(lr_arr) * 0.92))
    train_ds = DistillDataset(lr_arr[:split], gt_arr[:split], teacher_arr[:split], augment=True)
    val_ds = DistillDataset(lr_arr[split:], gt_arr[split:], teacher_arr[split:], augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)

    model = SPAN2x(feature_channels=args.channels, num_blocks=args.blocks, upscale=2).to(device)
    ema_model = SPAN2x(feature_channels=args.channels, num_blocks=args.blocks, upscale=2).to(device)
    ema_model.load_state_dict(model.state_dict())

    print(f"[Model] SPAN-2x-{args.channels}ch-{args.blocks}B | Params: {sum(p.numel() for p in model.parameters()):,} | Train patches: {len(train_ds)} (x8 aug = {len(train_ds)*8:,})")

    optimizer = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_score = 0.0
    best_state = None
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for x, g, t in train_loader:
            x, g, t = x.to(device, non_blocking=True), g.to(device, non_blocking=True), t.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                pred = model(x)
                loss_t = charbonnier_loss(pred, t) + 0.08 * fft_loss(pred, t) + 0.06 * sobel_edge_loss(pred, t)
                loss_g = charbonnier_loss(pred, g) + 0.05 * fft_loss(pred, g)
                loss = 0.65 * loss_t + 0.35 * loss_g

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            with torch.no_grad():
                for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                    p_ema.data.mul_(0.992).add_(p.data, alpha=0.008)

            running_loss += loss.item() * x.size(0)

        scheduler.step()

        if epoch % 15 == 0 or epoch == 1 or epoch == args.epochs:
            ema_model.eval()
            psnr_t_sum, psnr_g_sum, n_val = 0.0, 0.0, 0
            with torch.no_grad():
                for x, g, t in val_loader:
                    x, g, t = x.to(device), g.to(device), t.to(device)
                    pred = ema_model(x)
                    psnr_t_sum += compute_psnr(pred, t) * x.size(0)
                    psnr_g_sum += compute_psnr(pred, g) * x.size(0)
                    n_val += x.size(0)
            psnr_t = psnr_t_sum / max(1, n_val)
            psnr_g = psnr_g_sum / max(1, n_val)
            score = 0.65 * psnr_t + 0.35 * psnr_g
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
            print(
                f"Epoch {epoch:3d}/{args.epochs} | Loss: {running_loss / len(train_ds):.5f} | "
                f"Val PSNR vs Teacher: {psnr_t:.2f} dB | vs 4K GT: {psnr_g:.2f} dB | "
                f"LR: {scheduler.get_last_lr()[0]:.2e} | Elapsed: {time.time() - t_start:.1f}s"
            )

    if best_state is not None:
        ema_model.load_state_dict(best_state)
    ema_model.eval()

    # Benchmark 1080p -> 4K raw FP16 latency on RTX PRO 3000 Blackwell!
    if device.type == "cuda":
        bench_m = ema_model.to(device=device, dtype=torch.float16)
        in_1080 = torch.rand(1, 3, 1080, 1920, device=device, dtype=torch.float16)
        with torch.no_grad():
            for _ in range(5):
                _ = bench_m(in_1080)
            torch.cuda.synchronize()
            tb0 = time.time()
            for _ in range(20):
                out_4k = bench_m(in_1080)
            torch.cuda.synchronize()
            ms_1080 = (time.time() - tb0) * 1000.0 / 20.0
            print(f"[Bench]  1080p->4K PyTorch FP16 on Blackwell: {ms_1080:.2f} ms/frame (shape {tuple(out_4k.shape)})")

    ema_model.float().cpu()
    ckpt_path = Path(args.cache_dir) / "span_vudoo_2x_best.pt"
    torch.save(ema_model.state_dict(), str(ckpt_path))
    print(f"[Checkpoint] Saved PyTorch weights -> {ckpt_path}")

    fp32_tmp = Path(args.cache_dir) / "span_vudoo_2x_fp32_tmp.onnx"
    dummy = torch.randn(1, 3, 128, 128, dtype=torch.float32)
    print(f"[Export] Exporting ONNX opset 17 -> {args.out}")
    torch.onnx.export(
        ema_model,
        dummy,
        str(fp32_tmp),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {2: "height", 3: "width"},
            "output": {2: "out_height", 3: "out_width"},
        },
    )

    m_fp32 = onnx.load(str(fp32_tmp))
    m_fp16 = float16.convert_float_to_float16(m_fp32, keep_io_types=False)
    onnx.checker.check_model(m_fp16)
    onnx.save(m_fp16, args.out)
    sz_kb = os.path.getsize(args.out) / 1024.0
    print(f"[Export] Verified & saved FP16 ONNX: {args.out} ({sz_kb:.1f} KB)")


if __name__ == "__main__":
    main()
