import os
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from VGG import vgg19
from muon import get_muon_optimizer
from data.dataset import TrainingSet, ForecastingSet
from model import Model

# ───────────────────────────
# 默认配置（与你原来的保持一致）
RESOLUTION = (521, 721)
VARIABLE_NUMS = 25
INPUT_LEN = 2
ROLLOUT = 1
PATCH_SIZE = 1
DOWNSAMPLE_NUMS = 4
EMBED_DIM = 768            # 放大参数量
STAGE_NUMS = 48            # 偶数
NUM_HEADS = 8
WINDOW_SIZE = 7
ERA_VARIABLE_NUMS = 13 #ERA变量数
# 固定的模型输出目录
OUT_DIR = "/public/DataWarehouse/users/niuzeyi/region2/ainew2/outmodel"
LOG_TXT = os.path.join(OUT_DIR, "train_log.txt")  # ← 日志 txt 文件
# ───────────────────────────

def setup_dist():
    """初始化分布式"""
    if dist.is_initialized():
        return
    dist.init_process_group(backend="nccl")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))

def is_main():
    return int(os.environ.get("RANK", "0")) == 0

def ddp_print(*args, **kwargs):
    if is_main():
        print(*args, **kwargs)

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=1, help="per-GPU batch size")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--workers", type=int, default=4)
    # 默认 checkpoint 路径改到 OUT_DIR
    p.add_argument("--ckpt", type=str, default=f"{OUT_DIR}/model_best.pth")
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--amp", action="store_true", help="use mixed precision")
    # 训练稳定性/调度相关参数
    p.add_argument("--clip-grad", type=float, default=1.0, help="max grad-norm for clipping")
    p.add_argument("--warmup-epochs", type=int, default=5, help="linear warmup epochs")
    p.add_argument("--eta-min", type=float, default=1e-6, help="min lr for cosine annealing")
    # 保存设置：默认目录也固定为 OUT_DIR（仍可手动覆盖）
    p.add_argument("--ckpt-dir", type=str, default=OUT_DIR, help="directory to save per-epoch checkpoints")
    return p.parse_args()

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

def current_lr(optimizer):
    return optimizer.param_groups[0]["lr"]

# ───────────────────────────
# 轻量日志器：同时打印到终端和写入 txt（行缓冲 + 实时 flush）
class TeeLogger:
    def __init__(self, path, mode="a", encoding="utf-8"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        # newline='' 避免重复换行；buffering=1 行缓冲
        self.f = open(path, mode=mode, encoding=encoding, buffering=1)

    def log(self, s):
        print(s)
        self.f.write(s + "\n")
        self.f.flush()

    def close(self):
        try:
            self.f.flush()
            self.f.close()
        except Exception:
            pass
# ───────────────────────────

# ───────────────────────────
# 感知损失
class PerceptualLoss(nn.Module):
    def __init__(self):
        super(PerceptualLoss, self).__init__()
        loss_network = VGGFeatureExtractor()
        for param in loss_network.parameters():
            param.requires_grad = False
        self.loss_network = loss_network
        self.l2_loss = nn.MSELoss()


    def forward(self, high_resolution, fake_high_resolution):
        high_resolution = high_resolution.reshape(-1,1,high_resolution.shape[2],high_resolution.shape[3])
        fake_high_resolution = fake_high_resolution.reshape(-1,1,high_resolution.shape[2],high_resolution.shape[3])
        # 检查输入通道数是否为1，如果是，则复制为3个通道
        if high_resolution.shape[1] == 1:
            high_resolution = high_resolution.repeat(1, 3, 1, 1)
        if fake_high_resolution.shape[1] == 1:
            fake_high_resolution = fake_high_resolution.repeat(1, 3, 1, 1)

        self.loss_network.to(high_resolution.device,dtype = high_resolution.dtype)
        self.loss_network.eval()

        # 计算感知损失
        perception_loss = self.l2_loss(self.loss_network(high_resolution), self.loss_network(fake_high_resolution))
        return perception_loss

class VGGFeatureExtractor(nn.Module):
    def __init__(self, feature_layer=34, use_bn=False, use_input_norm=False):
        super(VGGFeatureExtractor, self).__init__()
        self.use_input_norm = use_input_norm
        model = vgg19(pretrained=False)
        # 加载本地预训练权重
        local_weights_path = '/public/DataWarehouse/users/niuzeyi/region2/ainew2/pre_train_model/vgg19.pth'
        model.load_state_dict(torch.load(local_weights_path))
        self.features = nn.Sequential(*list(model.features.children())[:(feature_layer + 1)])
        # No need to BP to variable
        for k, v in self.features.named_parameters():
            v.requires_grad = False

    def forward(self, x):
        # Assume input range is [0, 1]
        self.features = self.features.to(x.device)
        output = self.features(x)
        return output

# ───────────────────────────


def main():
    args = parse_args()
    setup_dist()
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = dist.get_world_size()
    set_seed(args.seed)

    device = torch.device(f"cuda:{local_rank}")

    # 主进程创建 logger
    logger = TeeLogger(LOG_TXT) if is_main() else None
    def log(msg):
        if is_main() and logger is not None:
            logger.log(msg)

    # ===== 模型 =====
    model = Model(
        resolution=RESOLUTION,
        variable_nums=VARIABLE_NUMS,
        input_time_steps=INPUT_LEN,
        patch_size=PATCH_SIZE,
        down_sample_nums=DOWNSAMPLE_NUMS,
        embed_dim=EMBED_DIM,
        stage_nums=STAGE_NUMS,
        num_heads=NUM_HEADS,
        window_size=WINDOW_SIZE,
        ERA_variable_nums = ERA_VARIABLE_NUMS,
        ERA_time_steps = ROLLOUT
    ).to(device)

    # 参数量（仅主进程打印 + 写日志）
    num_params = sum(p.numel() for p in model.parameters())
    log(f"[Model] params = {num_params/1e6:.2f} M")

    # DDP 包装
    model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
    lpips_loss = PerceptualLoss()

    # ===== 优化器 / 损失 =====
    criterion = nn.MSELoss().to(device)
    optimizer =get_muon_optimizer(model, lr=args.lr, weight_decay=0.001, momentum=0.95, adamw_betas=(0.9, 0.95), adamw_eps=1e-8)

    # 学习率衰减（Linear warmup → CosineAnnealing）
    total_epochs = max(1, args.epochs)
    warmup_epochs = max(0, min(args.warmup_epochs, total_epochs-1))
    scheds = []
    milestones = []
    if warmup_epochs > 0:
        scheds.append(lr_scheduler.LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs))
        milestones.append(warmup_epochs)
    t_max = max(1, total_epochs - warmup_epochs)
    scheds.append(lr_scheduler.CosineAnnealingLR(optimizer, T_max=t_max, eta_min=args.eta_min))
    scheduler = lr_scheduler.SequentialLR(optimizer, schedulers=scheds, milestones=milestones)

    # AMP（可选）
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    # ===== 断点恢复 =====
    best_acc = float("inf")
    os.makedirs(os.path.dirname(args.ckpt), exist_ok=True)  # 确保主 ckpt 路径目录存在
    if os.path.exists(args.ckpt):
        ckpt = torch.load(args.ckpt, map_location="cpu")
        model.module.load_state_dict(ckpt['state_dict'])
        optimizer.load_state_dict(ckpt['optimizer'])
        log(f"Loaded checkpoint from {args.ckpt}")
        if 'val_loss' in ckpt:
            best_acc = float(ckpt['val_loss'])

    # 固定保存目录（默认 OUT_DIR，可被 --ckpt-dir 覆盖）
    base_dir = os.path.abspath(args.ckpt_dir)
    os.makedirs(base_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(args.ckpt))[0] or "model"

    log(f"[SAVE] checkpoints will be written to: {base_dir}")
    log(f"[LOG ] training log file: {LOG_TXT}")


    # ===== 数据集 & 分布式采样器 =====
    train_set = TrainingSet(INPUT_LEN, ROLLOUT)
    val_set   = ForecastingSet(INPUT_LEN, ROLLOUT)

    train_sampler = DistributedSampler(train_set, shuffle=True,  drop_last=False)
    val_sampler   = DistributedSampler(val_set,   shuffle=False, drop_last=False)

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        sampler=train_sampler,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        sampler=val_sampler,
        num_workers=max(1, args.workers // 2),
        pin_memory=True,
        persistent_workers=args.workers > 0
    )


    # ===== 训练循环 =====
    for epoch in range(args.epochs):
        train_sampler.set_epoch(epoch)

        # ---------- Train ----------
        model.train()
        for step, batch in enumerate(train_loader):
            inp = batch[0].to(device, dtype=torch.float32)  # [B, T, C, H, W]
            tgt = batch[1].to(device, dtype=torch.float32)  # [B, R, C, H, W]
            era5 = batch[2].to(device, dtype=torch.float32)  # [B, R, C, H, W]

            optimizer.zero_grad(set_to_none=True)

            preds = []
            cur = inp
            with torch.cuda.amp.autocast(enabled=args.amp):
                for i in range(ROLLOUT):
                    #目标帧对应的ERA5
                    target_frame_era5 = era5[:, i:i+1, :, :, :]

                    out = model(cur, target_frame_era5)   # [B, C, H, W]
                    preds.append(out)
                    cur = torch.cat((cur[:, 1:, ...], out.unsqueeze(1)), dim=1)

                loss = criterion(tgt, torch.stack(preds, dim=1)) + 0.1 * lpips_loss(tgt, torch.stack(preds, dim=1))

            if step % 10 == 0 and is_main():
                log(f"epoch {epoch} - step {step}: loss {loss.item():.5f} | lr {current_lr(optimizer):.3e}")

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if args.clip_grad is not None and args.clip_grad > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.clip_grad)
            scaler.step(optimizer)
            scaler.update()

            del preds, loss

        # ---------- Eval ----------
        model.eval()
        val_sum = torch.zeros(1, device=device)
        val_cnt = torch.zeros(1, device=device)
        with torch.no_grad():
            for step, batch in enumerate(val_loader):
                inp = batch[0].to(device, dtype=torch.float32)
                tgt = batch[1].to(device, dtype=torch.float32)
                era5 = batch[2].to(device, dtype=torch.float32)  # [B, R, C, H, W]

                preds = []
                cur = inp
                with torch.cuda.amp.autocast(enabled=args.amp):
                    for i in range(ROLLOUT):
                        #目标帧对应的ERA5
                        target_frame_era5 = era5[:, i:i+1, :, :, :]

                        out = model(cur, target_frame_era5)   # [B, C, H, W]
                        preds.append(out)
                        cur = torch.cat((cur[:, 1:, ...], out.unsqueeze(1)), dim=1)

                    batch_loss = criterion(tgt, torch.stack(preds, dim=1)) + 0.1 * lpips_loss(tgt, torch.stack(preds, dim=1))

                val_sum += batch_loss.detach()
                val_cnt += 1

        dist.all_reduce(val_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(val_cnt, op=dist.ReduceOp.SUM)
        val_loss = (val_sum / torch.clamp_min(val_cnt, 1)).item()

        log(f"epoch {epoch} - forecast error {val_loss:.5f} | lr {current_lr(optimizer):.3e}")

        scheduler.step()

        # === 保存模型（仅主进程） ===
        if is_main():
            state = {
                'epoch': epoch,
                'val_loss': val_loss,
                'state_dict': model.module.state_dict(),
                'optimizer': optimizer.state_dict(),
            }

            # 每一轮都保存到固定目录
            per_epoch_path = os.path.join(base_dir, f"{base_name}_epoch{epoch:04d}.pth")
            torch.save(state, per_epoch_path)
            log(f"Checkpoint saved: {per_epoch_path}")

            if val_loss < best_acc:
                best_acc = val_loss
                best_path = os.path.join(base_dir, f"{base_name}_best.pth")
                torch.save(state, best_path)
                log(f"New best ({best_acc:.5f}). Saved: {best_path}")

            latest_path = os.path.join(base_dir, f"{base_name}_latest.pth")
            try:
                torch.save(state, latest_path)
                log(f"Latest checkpoint updated: {latest_path}")
            except Exception:
                pass

        dist.barrier()

    if is_main():
        log("Training done.")
        logger.close()

if __name__ == "__main__":
    os.environ.setdefault("NCCL_ASYNC_ERROR_HANDLING", "1")
    os.environ.setdefault("NCCL_P2P_DISABLE", "0")
    os.environ.setdefault("NCCL_IB_DISABLE", "0")
    main()
