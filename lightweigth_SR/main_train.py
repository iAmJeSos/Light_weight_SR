import os
import math

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data.dataset_sr import SRDataset
from models.our_model import SwinIR
from trainers.trainer import Trainer
import torch.nn.functional as F

class L1_SSIM_Loss(nn.Module):
    def __init__(self, alpha=0.84, window_size=11, channels=3):
        super().__init__()
        self.alpha = alpha
        self.window_size = window_size
        self.channels = channels
        self.C1 = 0.01 ** 2
        self.C2 = 0.03 ** 2

        coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
        g = torch.exp(-(coords ** 2) / (2 * 1.5 ** 2))
        g /= g.sum()
        window = g.outer(g).expand(channels, 1, window_size, window_size).contiguous()
        self.register_buffer('window', window)  # moves to device automatically, built once

    def _ssim(self, x, y):
        pad = self.window_size // 2
        C = self.channels

        mu_x = F.conv2d(x, self.window, padding=pad, groups=C)
        mu_y = F.conv2d(y, self.window, padding=pad, groups=C)

        mu_x2, mu_y2, mu_xy = mu_x ** 2, mu_y ** 2, mu_x * mu_y

        sigma_x2 = F.conv2d(x * x, self.window, padding=pad, groups=C) - mu_x2
        sigma_y2 = F.conv2d(y * y, self.window, padding=pad, groups=C) - mu_y2
        sigma_xy = F.conv2d(x * y, self.window, padding=pad, groups=C) - mu_xy

        num = (2 * mu_xy + self.C1) * (2 * sigma_xy + self.C2)
        den = (mu_x2 + mu_y2 + self.C1) * (sigma_x2 + sigma_y2 + self.C2)

        return 1 - (num / den).mean()

    def forward(self, sr, hr):
        return (1 - self.alpha) * F.l1_loss(sr, hr) + self.alpha * self._ssim(sr, hr)

# ---------------------------------------------------------
# PSNR  (benchmark protocol — matches main_test_swinir.py)
# ---------------------------------------------------------
#
# The official SwinIR test computes PSNR on uint8 images, shaves
# `scale` pixels off each border, and reports both RGB and the
# Y (luminance) channel. We replicate that exactly here so the
# training-time validation number is directly comparable to the
# test script — no FP16, no float-vs-uint8 gap, no center crop.

def _tensor_to_uint8(t):
    # t: CHW float tensor in [0,1] (RGB)  ->  HWC uint8 numpy (RGB)
    img = t.detach().clamp(0, 1).cpu().numpy()
    img = np.transpose(img, (1, 2, 0))
    return (img * 255.0).round().astype(np.uint8)


def _rgb_to_y(img):
    # img: HWC float [0,255] RGB  ->  HW float Y in [16,235]
    # Same ITU-R BT.601 coefficients SwinIR/BasicSR use for PSNR_Y.
    return np.dot(img, [65.481, 128.553, 24.966]) / 255.0 + 16.0


def calculate_psnr_np(sr, hr, crop_border, test_y_channel=False):
    # sr, hr: HWC uint8 RGB, identical shape
    sr = sr.astype(np.float64)
    hr = hr.astype(np.float64)

    if crop_border > 0:
        sr = sr[crop_border:-crop_border, crop_border:-crop_border, ...]
        hr = hr[crop_border:-crop_border, crop_border:-crop_border, ...]

    if test_y_channel:
        sr = _rgb_to_y(sr)
        hr = _rgb_to_y(hr)

    mse = np.mean((sr - hr) ** 2)

    if mse == 0:
        return float('inf')

    return 20.0 * math.log10(255.0 / math.sqrt(mse))


# ---------------------------------------------------------
# VALIDATION
# ---------------------------------------------------------

def validate(model, val_loader, device, scale=4):

    model.eval()

    total_psnr = 0.0
    total_psnr_y = 0.0
    n = 0

    with torch.no_grad():

        for lr, hr in val_loader:

            lr = lr.to(device, non_blocking=True)

            # Full FP32 inference on the whole image — no autocast.
            # This is what makes the number match the benchmark test.
            sr = model(lr)

            sr_img = _tensor_to_uint8(sr[0])
            hr_img = _tensor_to_uint8(hr[0])

            # guard against any 1-px size mismatch
            H = min(sr_img.shape[0], hr_img.shape[0])
            W = min(sr_img.shape[1], hr_img.shape[1])
            sr_img = sr_img[:H, :W]
            hr_img = hr_img[:H, :W]

            total_psnr   += calculate_psnr_np(sr_img, hr_img, crop_border=scale, test_y_channel=False)
            total_psnr_y += calculate_psnr_np(sr_img, hr_img, crop_border=scale, test_y_channel=True)
            n += 1

    return total_psnr / n, total_psnr_y / n


# ---------------------------------------------------------
# LOAD PRETRAINED
# ---------------------------------------------------------

def load_pretrained(model, path, device):
    """
    Load official SwinIR checkpoint with strict=False.
    Handles the three common formats:
      - {"params": state_dict}
      - {"params_ema": state_dict}
      - plain state_dict
    Routing keys (new) will be missing — that is expected.
    """

    raw = torch.load(path, map_location=device)

    if isinstance(raw, dict) and "params_ema" in raw:
        state_dict = raw["params_ema"]
    elif isinstance(raw, dict) and "params" in raw:
        state_dict = raw["params"]
    elif isinstance(raw, dict) and "model" in raw:
        state_dict = raw["model"]
    else:
        state_dict = raw

    missing, unexpected = model.load_state_dict(state_dict, strict=False)

    routing_keys = [k for k in missing if "routing" in k or "gate" in k]
    other_missing = [k for k in missing if k not in routing_keys]

    print(f"  Loaded   : {len(state_dict) - len(unexpected)} keys")
    print(f"  New (routing): {len(routing_keys)} keys  <- expected, zero-init gate")

    if other_missing:
        print(f"  WARNING — {len(other_missing)} unexpected missing keys:")
        for k in other_missing[:5]:
            print(f"    {k}")

    if unexpected:
        print(f"  Skipped (not in model): {len(unexpected)} keys")

    return model


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    # ---------------------------------------------------------
    # DEVICE
    # ---------------------------------------------------------

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    torch.backends.cudnn.benchmark = True
    # set_float32_matmul_precision('high') enables TF32 on Ampere+ (Tensor Cores).
    # GTX 1660 is Turing without Tensor Cores, so this line is a no-op — harmless but does nothing.
    torch.set_float32_matmul_precision('high')

    # ---------------------------------------------------------
    # DATA PATHS
    # ---------------------------------------------------------

    HR_DIR     = "./datasets/train_data/HR"
    LR_DIR     = "./datasets/train_data/LR"
    VAL_HR_DIR = "./datasets/validate_data/HR"
    VAL_LR_DIR = "./datasets/validate_data/LR"

    # ---------------------------------------------------------
    # PRETRAINED CONFIG
    # Set PRETRAINED_PATH to your SwinIR-S x4 .pth file to fine-tune.
    # Set to None to train from scratch.
    # Official weights: https://github.com/JingyunLiang/SwinIR/releases
    # File: 001_classicalSR_DF2K_s64w8_SwinIR-S_x4.pth
    # ---------------------------------------------------------

    # Warm restart: continue training from our own best checkpoint.
    # (Must be OUR architecture's weights — official SwinIR-S weights do
    #  NOT fit: different #blocks/#layers, so they wouldn't load usefully.)
    PRETRAINED_PATH = "./experiments/checkpoints/best_student.pth"

    USE_PRETRAINED = (
        PRETRAINED_PATH is not None
        and os.path.exists(PRETRAINED_PATH)
    )
    

    # ---------------------------------------------------------
    # TRAIN CONFIG  (auto-switches based on mode)
    # ---------------------------------------------------------
    #
    # GTX 1660 6GB tuning:
    #   - 6GB GDDR5 allows a larger per-step batch than the old 4GB config.
    #   - GRAD_ACCUM_STEPS is halved so the effective batch stays at 32 (16 * 2).
    #   - AMP (FP16) is kept ON: GTX 1660 has no Tensor Cores so it won't
    #     accelerate compute, but it still cuts activation memory by ~40%,
    #     which matters on GDDR5.
    #   - USE_COMPILE stays False: torch.compile gives no benefit on Turing
    #     without Tensor Cores and adds compilation overhead.
    #   If you OOM, drop BATCH_SIZE to 8 and raise GRAD_ACCUM_STEPS to 4.
    # ---------------------------------------------------------

    BATCH_SIZE        = 8
    GRAD_ACCUM_STEPS  = 4          # effective batch = BATCH_SIZE * GRAD_ACCUM_STEPS = 32
    USE_AMP           = True
    GRAD_CLIP         = 1.0
    PATIENCE          = 40
    USE_COMPILE       = False      # GTX 1660 has no Tensor Cores — compile adds overhead, no gain

    if USE_PRETRAINED:
        # Warm restart (SGDR-style): bump LR back UP to half the scratch peak
        # so the model can escape its current basin, then cosine-anneal all the
        # way down to 1e-7. A gentle 5e-5 polish barely moves an already-trained
        # model — this moderate restart is what actually buys extra PSNR.
        TOTAL_ITERS  = 150_000
        WARMUP_ITERS = 2_000
        LR           = 2e-5
    else:
        # Scratch: full SwinIR-S paper recipe
        TOTAL_ITERS  = 500_000
        WARMUP_ITERS = 10_000
        LR           = 2e-4

    SAVE_DIR = "./experiments/checkpoints"

    os.makedirs(SAVE_DIR, exist_ok=True)

    # Warm-restart outputs go to separate files so the source checkpoint
    # (best_student.pth) is never overwritten — even by an early dipped epoch.
    if USE_PRETRAINED:
        BEST_NAME   = "best_student_ft"
        LATEST_NAME = "latest_ft.pth"
    else:
        BEST_NAME   = "best_student.pth"
        LATEST_NAME = "latest.pth"

    # ---------------------------------------------------------
    # DATASET
    # ---------------------------------------------------------

    train_dataset = SRDataset(
        HR_DIR,
        LR_DIR,
        patch_size=96,
        scale=4,
        is_train=True
    )

    # Windows note: process-spawn is heavier than Linux fork, so
    # 4 workers is the practical sweet spot for a 6-8 core laptop.
    # Bump to 6 only if CPU is clearly idle during training.
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        drop_last=True
    )

    val_dataset = SRDataset(
        VAL_HR_DIR,
        VAL_LR_DIR,
        patch_size=96,
        scale=4,
        is_train=False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True
    )

    # ---------------------------------------------------------
    # MODEL
    # ---------------------------------------------------------

    model = SwinIR(
        upscale=4,
        img_size=64,
        window_size=8,
        img_range=1.,
        depths=[3, 3, 3, 3, 3], # 5 RSTBs x depth 3 — routing compensates
        embed_dim=60,           # divisible by 6 (60/6=10 dims per head)
        num_heads=[6, 6, 6, 6, 6],
        mlp_ratio=2,
        upsampler='pixelshuffledirect',
    ).to(DEVICE)

    # ---------------------------------------------------------
    # LOAD PRETRAINED (if available)
    # ---------------------------------------------------------

    if USE_PRETRAINED:
        print(f"\nLoading pretrained SwinIR-S from: {PRETRAINED_PATH}")
        model = load_pretrained(model, PRETRAINED_PATH, DEVICE)
        print("Fine-tuning mode — routing learns on top of pretrained base\n")
    else:
        print("\nNo pretrained weights found — training from scratch\n")

    # ---------------------------------------------------------
    # OPTIONAL: torch.compile (high-end GPU only)
    # ---------------------------------------------------------

    if USE_COMPILE:
        try:
            model = torch.compile(model, mode='reduce-overhead')
            print("torch.compile enabled")
        except Exception:
            print("torch.compile not available, continuing without it")

    # ---------------------------------------------------------
    # ITER-BASED EPOCH CALCULATION
    # ---------------------------------------------------------

    # 1 "iter" in the paper recipe == 1 optimizer step, which now
    # corresponds to GRAD_ACCUM_STEPS micro-batches.
    iters_per_epoch = len(train_loader) // GRAD_ACCUM_STEPS
    total_epochs    = math.ceil(TOTAL_ITERS / iters_per_epoch)
    warmup_epochs   = math.ceil(WARMUP_ITERS / iters_per_epoch)
    cosine_epochs   = max(total_epochs - warmup_epochs, 1)

    # ---------------------------------------------------------
    # OPTIMIZER
    # ---------------------------------------------------------

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LR,
        betas=(0.9, 0.99)
    )

    # ---------------------------------------------------------
    # LR SCHEDULER
    # ---------------------------------------------------------

    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cosine_epochs,
        eta_min=1e-7
    )

    # ---------------------------------------------------------
    # AMP SCALER
    # ---------------------------------------------------------

    scaler = torch.amp.GradScaler('cuda', enabled=USE_AMP)

    # ---------------------------------------------------------
    # TRAINER
    # ---------------------------------------------------------

    # Pure L1 for scratch training — matches original SwinIR paper recipe.
    # Switch to L1_SSIM_Loss(alpha=0.84) only when fine-tuning a checkpoint
    # that already produces reasonable output (stable SSIM gradients).
    criterion = nn.L1Loss()

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=DEVICE,
        scaler=scaler,
        use_amp=USE_AMP,
        grad_clip=GRAD_CLIP,
        grad_accum_steps=GRAD_ACCUM_STEPS
    )

    # ---------------------------------------------------------
    # TRAINING LOOP
    # ---------------------------------------------------------

    counter     = 0
    total_iters = 0

    # Seed best_psnr with the loaded model's ACTUAL PSNR before any training.
    # This (a) re-baselines with the fixed full-image FP32 validation, and
    # (b) guarantees the warm restart only saves a checkpoint once it truly
    # beats where we started — the LR bump dips PSNR before it recovers.
    if USE_PRETRAINED:
        base_rgb, base_y = validate(model, val_loader, DEVICE, scale=4)
        best_psnr = base_rgb
        print(f"Starting baseline (fixed val) — "
              f"PSNR_RGB: {base_rgb:.2f} dB | PSNR_Y: {base_y:.2f} dB\n")
    else:
        best_psnr = 0

    mode_str = "fine-tune" if USE_PRETRAINED else "scratch"
    print(f"Training ({mode_str}) — target {TOTAL_ITERS:,} iters")
    print(f"Per-step batch: {BATCH_SIZE}  x  accum: {GRAD_ACCUM_STEPS}  "
          f"=  effective batch: {BATCH_SIZE * GRAD_ACCUM_STEPS}")
    print(f"~{iters_per_epoch} iters/epoch  =>  ~{total_epochs} epochs")
    print(f"Warmup: {warmup_epochs} epochs  |  Cosine: {cosine_epochs} epochs\n")

    for epoch in range(total_epochs):

        print(f"Epoch {epoch + 1}/{total_epochs}  |  iters {total_iters:,}/{TOTAL_ITERS:,}")

        # ---------------------------------------------------------
        # LR: warmup then cosine
        # ---------------------------------------------------------

        if epoch < warmup_epochs:

            warmup_lr = LR * float(epoch + 1) / warmup_epochs

            for pg in optimizer.param_groups:
                pg["lr"] = warmup_lr

        else:

            cosine_scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]

        print(f"LR : {current_lr:.8f}")

        # ---------------------------------------------------------
        # TRAIN
        # ---------------------------------------------------------

        model.train()

        loss = trainer.train_epoch()

        total_iters += iters_per_epoch

        # free training activations before validation — important on 4GB
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

        # ---------------------------------------------------------
        # VALIDATE
        # ---------------------------------------------------------

        avg_psnr, avg_psnr_y = validate(
            model=model,
            val_loader=val_loader,
            device=DEVICE,
            scale=4
        )

        print(f"Loss     : {loss:.4f}")
        print(f"PSNR_RGB : {avg_psnr:.2f} dB   |   PSNR_Y : {avg_psnr_y:.2f} dB")

        # ---------------------------------------------------------
        # SAVE BEST
        # ---------------------------------------------------------

        if avg_psnr > best_psnr:

            best_psnr = avg_psnr
            counter   = 0

            torch.save(
                model.state_dict(),
                os.path.join(SAVE_DIR, f"{BEST_NAME}")
            )

            print(f"Best model saved! ({BEST_NAME})")

        else:

            counter += 1

            print(f"No improvement for {counter} epochs")

        # ---------------------------------------------------------
        # SAVE LATEST
        # ---------------------------------------------------------

        torch.save(
            {
                "epoch"    : epoch,
                "iters"    : total_iters,
                "model"    : model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "psnr"     : avg_psnr
            },
            os.path.join(SAVE_DIR, LATEST_NAME)
        )

        # ---------------------------------------------------------
        # EARLY STOPPING / ITER STOP
        # ---------------------------------------------------------

        if counter >= PATIENCE:

            print("\nEarly stopping triggered!")

            break

        if total_iters >= TOTAL_ITERS:

            break

    # ---------------------------------------------------------
    # FINISHED
    # ---------------------------------------------------------

    print("\nTraining Finished!")
    print(f"Mode       : {mode_str}")
    print(f"Best PSNR  : {best_psnr:.2f} dB")
    print(f"Total iters: {total_iters:,}")


# ---------------------------------------------------------
# RUN
# ---------------------------------------------------------

if __name__ == '__main__':

    main()
