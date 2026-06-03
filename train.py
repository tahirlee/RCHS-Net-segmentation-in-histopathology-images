import random
import torch
import torch.nn.functional as F
import torch.nn as nn
import os
import numpy as np
import argparse
from datetime import datetime
import torch.backends.cudnn as cudnn
import sys
import time
import math
import gc
import ctypes

from model.student_net import student_net
from data import get_loader, NUM_CLASSES, CLASS_NAMES
from loss import SegLoss                  # ← simple Dice + BCE

torch.cuda.set_device(0)


# ============================================================================
# Memory utilities
# ============================================================================

def gpu_mem_str():
    alloc = torch.cuda.memory_allocated()  / 1024**3
    total = torch.cuda.get_device_properties(0).total_memory / 1024**3
    pct   = alloc / total * 100
    return f"{alloc:.2f}/{total:.1f}GB ({pct:.0f}%)"


def check_memory_warning(warn_pct=90.0):
    alloc = torch.cuda.memory_allocated()
    total = torch.cuda.get_device_properties(0).total_memory
    pct   = alloc / total * 100
    if pct >= warn_pct:
        print(f"\n  [MEM WARNING] GPU at {pct:.0f}%  "
              f"({alloc/1024**3:.2f}/{total/1024**3:.1f} GB)  "
              f"consider reducing --batchsize")


def full_memory_cleanup():
    """Periodic in-training cleanup (keeps model alive)."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    alloc  = torch.cuda.memory_allocated()  / 1024**3
    reserv = torch.cuda.memory_reserved()   / 1024**3
    total  = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"  [Memory cleanup]  allocated={alloc:.2f}GB  "
          f"reserved={reserv:.2f}GB  total={total:.1f}GB")


def full_release(model, optimizer, criterion, train_loader, val_loader):
    """
    Complete memory release at end of training.
    Deletes all major objects, flushes GPU, and tells Windows
    to reclaim the RAM held by Python back to the OS.
    After this PyCharm can run testing without restarting.
    """
    print(f"\n{'='*70}")
    print("  Full memory release ...")
    print(f"  GPU before : {gpu_mem_str()}")

    # Delete all large objects
    try: del model
    except: pass
    try: del optimizer
    except: pass
    try: del criterion
    except: pass
    try: del train_loader
    except: pass
    try: del val_loader
    except: pass

    # GPU flush
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    gc.collect()

    print(f"  GPU after  : {gpu_mem_str()}")

    # Tell Windows to release RAM back to the OS
    # (prevents PyCharm from becoming unresponsive)
    try:
        ctypes.windll.kernel32.SetProcessWorkingSetSize(
            ctypes.windll.kernel32.GetCurrentProcess(), -1, -1)
        print("  RAM released to OS  (Windows)")
    except Exception:
        pass   # silently skip on non-Windows

    print("  Memory fully released. Safe to run testing now.")
    print(f"{'='*70}\n")


# ============================================================================
# Cosine LR with linear warmup
# ============================================================================

def get_lr(epoch, base_lr, warmup_epochs, total_epochs, min_lr_ratio=0.01):
    if epoch < warmup_epochs:
        return base_lr * (0.1 + 0.9 * (epoch / max(warmup_epochs, 1)))
    progress = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1)
    cosine   = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


# ============================================================================
# Arguments
# ============================================================================

parser = argparse.ArgumentParser()

# Training
parser.add_argument('--epoch',         type=int,   default=150)
parser.add_argument('--lr',            type=float, default=1e-3)
parser.add_argument('--batchsize',     type=int,   default=16)
parser.add_argument('--trainsize',     type=int,   default=224)
parser.add_argument('--clip',          type=float, default=0.5)
parser.add_argument('--patience',      type=int,   default=20)
parser.add_argument('--warmup_epochs', type=int,   default=5)
parser.add_argument('--min_lr_ratio',  type=float, default=0.01)
parser.add_argument('--seed',          type=int,   default=123)
parser.add_argument('--deterministic', type=int,   default=0)
parser.add_argument('--weight_decay',  type=float, default=1e-4)

# Memory
parser.add_argument('--clean_every',  type=int,   default=2)
parser.add_argument('--warn_gpu_pct', type=float, default=90.0)

# Dataset
parser.add_argument('--data_root',    type=str,   default='./dataset/EBHI')

# Model
parser.add_argument('--model_name',         type=str, default='student_net_no_kd')
parser.add_argument('--trained_model_name', type=str, default='student_no_kd_model_lr3')
parser.add_argument('--use_mixstyle',       type=int, default=1)

# Loss weights
parser.add_argument('--w_seg', type=float, default=1.0,
                    help='weight for seg head loss')
parser.add_argument('--w_bnd', type=float, default=0.3,
                    help='weight for auxiliary boundary head loss')

# Augmentation
parser.add_argument('--augmentation_level', type=str, default='light',
                    choices=['light', 'medium', 'aggressive'])

opt = parser.parse_args()


# ============================================================================
# Per-class metric tracker
# ============================================================================

class PerClassMetrics:
    def __init__(self, num_classes=NUM_CLASSES, threshold=0.5):
        self.num_classes = num_classes
        self.threshold   = threshold
        self.reset()

    def reset(self):
        self.tp = np.zeros(self.num_classes)
        self.fp = np.zeros(self.num_classes)
        self.fn = np.zeros(self.num_classes)

    def update(self, preds, targets, class_ids):
        preds_bin = (preds.detach().cpu() > self.threshold).float()
        targets   = targets.detach().cpu()
        class_ids = class_ids.detach().cpu().numpy()
        for b, cls in enumerate(class_ids):
            p = preds_bin[b].view(-1).numpy()
            t = targets[b].view(-1).numpy()
            self.tp[cls] += (p * t).sum()
            self.fp[cls] += (p * (1-t)).sum()
            self.fn[cls] += ((1-p) * t).sum()

    def compute(self):
        results   = {}
        dice_list = []
        iou_list  = []
        for c in range(self.num_classes):
            tp, fp, fn = self.tp[c], self.fp[c], self.fn[c]
            dice = (2*tp) / (2*tp + fp + fn + 1e-6)
            iou  = tp     / (tp  + fp + fn + 1e-6)
            prec = tp     / (tp  + fp      + 1e-6)
            rec  = tp     / (tp  + fn      + 1e-6)
            results[CLASS_NAMES[c]] = {
                'Dice': round(dice, 4), 'IoU':  round(iou,  4),
                'Prec': round(prec, 4), 'Rec':  round(rec,  4),
            }
            dice_list.append(dice)
            iou_list.append(iou)
        results['mean'] = {
            'Dice': round(float(np.mean(dice_list)), 4),
            'IoU':  round(float(np.mean(iou_list)),  4),
        }
        return results

    def print_table(self, results, header=''):
        if header:
            print(f'\n  {header}')
        print(f"  {'Class':<22s}  {'Dice':>6}  {'IoU':>6}  "
              f"{'Prec':>6}  {'Rec':>6}")
        print(f"  {'-'*22}  {'-'*6}  {'-'*6}  {'-'*6}  {'-'*6}")
        for cls in CLASS_NAMES:
            m = results[cls]
            print(f"  {cls:<22s}  {m['Dice']:>6.4f}  {m['IoU']:>6.4f}  "
                  f"{m['Prec']:>6.4f}  {m['Rec']:>6.4f}")
        m = results['mean']
        print(f"  {'MEAN':<22s}  {m['Dice']:>6.4f}  {m['IoU']:>6.4f}")


# ============================================================================
# Train one epoch
# ============================================================================

def train_one_epoch(train_loader, model, optimizer, criterion,
                    metric_tracker, epoch, total_step):
    model.train()
    metric_tracker.reset()
    total_loss    = 0.0
    loss_dict_sum = {}

    print(f"\n{'='*70}")
    print(f"Epoch [{epoch}/{opt.epoch}]  --  [student_net  NO KD]  "
          f"GPU: {gpu_mem_str()}")
    print(f"{'='*70}")

    for i, (images, masks, class_ids) in enumerate(train_loader, start=1):
        t0 = time.time()
        try:
            optimizer.zero_grad()

            images    = images.cuda()
            masks     = masks.cuda()
            class_ids = class_ids.cuda()

            seg, bnd = model.forward_with_boundary(images, class_ids)

            if seg.shape[-2:] != masks.shape[-2:]:
                seg = F.interpolate(seg, size=masks.shape[-2:],
                                    mode='bilinear', align_corners=False)
                bnd = F.interpolate(bnd, size=masks.shape[-2:],
                                    mode='bilinear', align_corners=False)

            l_seg, ld = criterion(seg, masks)
            l_bnd, _  = criterion(bnd, masks)
            loss = opt.w_seg * l_seg + opt.w_bnd * l_bnd

            loss.backward()

            if opt.clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), opt.clip)
            optimizer.step()

            loss = loss.detach()
            total_loss += loss.item()
            ld['bnd_aux'] = l_bnd.item()
            for k, v in ld.items():
                loss_dict_sum[k] = loss_dict_sum.get(k, 0.0) + v

            metric_tracker.update(seg, masks, class_ids)

            if i % 20 == 0 or i == total_step:
                lr  = optimizer.param_groups[0]['lr']
                lss = ', '.join(f'{k}: {v:.4f}' for k, v in ld.items())
                print(f'  {datetime.now():%H:%M:%S}  '
                      f'Step [{i:04d}/{total_step}]  '
                      f'LR: {lr:.2e}  Loss: {loss.item():.4f}  [{lss}]  '
                      f'GPU: {gpu_mem_str()}  '
                      f'({time.time()-t0:.1f}s)')

            if i % 50 == 0:
                check_memory_warning(opt.warn_gpu_pct)

        except torch.cuda.OutOfMemoryError:
            print(f"\n  [OOM] Batch {i} -- clearing and skipping ...")
            optimizer.zero_grad()
            gc.collect()
            torch.cuda.empty_cache()
            continue

        except Exception as e:
            print(f"  ERROR batch {i}: {e} -- skipping")
            continue

    n       = max(total_step, 1)
    avg_ld  = {k: v/n for k, v in loss_dict_sum.items()}
    results = metric_tracker.compute()
    print(f"\n  Avg train loss: {total_loss/n:.4f}  "
          + '  '.join(f'{k}: {v/n:.4f}' for k, v in avg_ld.items()))
    metric_tracker.print_table(results, header='Train metrics (per class):')
    return total_loss / n, avg_ld, results


# ============================================================================
# Validate
# ============================================================================

@torch.no_grad()
def validate(val_loader, model, criterion, metric_tracker):
    model.eval()
    metric_tracker.reset()
    total_loss    = 0.0
    loss_dict_sum = {}
    n_batches     = len(val_loader)

    print("\n  Validating ...", end='', flush=True)
    t_start = time.time()

    for i, (images, masks, class_ids) in enumerate(val_loader, start=1):
        try:
            images    = images.cuda()
            masks     = masks.cuda()
            class_ids = class_ids.cuda()

            preds = model(images, class_ids)
            if preds.shape[-2:] != masks.shape[-2:]:
                preds = F.interpolate(preds, size=masks.shape[-2:],
                                      mode='bilinear', align_corners=False)

            loss, ld = criterion(preds, masks)
            total_loss += loss.item()
            for k, v in ld.items():
                loss_dict_sum[k] = loss_dict_sum.get(k, 0.0) + v

            metric_tracker.update(preds, masks, class_ids)

            if i % 10 == 0 or i == n_batches:
                print(f' {i}/{n_batches}', end='', flush=True)

        except Exception as e:
            print(f"\n  Val batch {i}: {e} -- skipping")
            continue

    print(f'  ({time.time()-t_start:.1f}s)')
    n       = max(n_batches, 1)
    avg_ld  = {k: v/n for k, v in loss_dict_sum.items()}
    results = metric_tracker.compute()
    return total_loss / n, avg_ld, results


# ============================================================================
# Main
# ============================================================================

def main():
    if opt.deterministic:
        cudnn.benchmark     = False
        cudnn.deterministic = True
    else:
        cudnn.benchmark     = True
        cudnn.deterministic = False

    random.seed(opt.seed)
    np.random.seed(opt.seed)
    torch.manual_seed(opt.seed)
    torch.cuda.manual_seed(opt.seed)

    print(f"  [Memory] GPU at start: {gpu_mem_str()}")

    # ── Data ─────────────────────────────────────────────────────────────
    print("Loading datasets ...")
    train_loader = get_loader(
        root=opt.data_root, split='train',
        batchsize=opt.batchsize, trainsize=opt.trainsize,
        mode='train', augmentation_level=opt.augmentation_level,
        shuffle=True, num_workers=0, pin_memory=False,
    )
    val_loader = get_loader(
        root=opt.data_root, split='val',
        batchsize=opt.batchsize, trainsize=opt.trainsize,
        mode='val', augmentation_level='light',
        shuffle=False, num_workers=0, pin_memory=False,
    )
    total_step = len(train_loader)

    # ── Model ─────────────────────────────────────────────────────────────
    print(f"\nInitialising {opt.model_name} ...")
    model = student_net(
        num_channels=3,
        num_classes=1,
        num_disease_classes=NUM_CLASSES,
        pretrained=True,
        use_mixstyle=bool(opt.use_mixstyle),
    )
    model.cuda()

    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters      : {total_params:,}")
    print(f"  Approx size     : {total_params * 4 / 1e6:.2f} MB (FP32)")
    print(f"  vs teacher 2.2M : {2_200_511 / total_params:.1f}x compression")
    print(f"  GPU after model : {gpu_mem_str()}")

    # ── Optimiser ─────────────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=opt.lr,
                                  weight_decay=opt.weight_decay)

    # ── Loss: Dice + BCE ──────────────────────────────────────────────────
    criterion = SegLoss(smooth=1.0).cuda()

    metric_tracker = PerClassMetrics(num_classes=NUM_CLASSES)

    print(f"\nOptimiser    : AdamW  wd={opt.weight_decay}")
    print(f"LR schedule  : {opt.warmup_epochs} ep warmup then cosine -> "
          f"x{opt.min_lr_ratio}")
    print(f"LR init      : {opt.lr:.1e}")
    print(f"Loss         : Dice + BCE  (balanced data, equal weights)")
    print(f"  w_seg      = {opt.w_seg}  (seg head)")
    print(f"  w_bnd      = {opt.w_bnd}  (aux boundary head)")
    print(f"Batch size   : {opt.batchsize}  clip={opt.clip}")
    print(f"Augment      : {opt.augmentation_level}")
    print(f"Patience     : {opt.patience} epochs")
    print(f"Data         : {opt.data_root}")
    print(f"Classes      : {CLASS_NAMES}")

    save_path = f"trained_models/{opt.model_name}/"
    os.makedirs(save_path, exist_ok=True)

    # ── Training loop ─────────────────────────────────────────────────────
    best_val_loss    = float('inf')
    best_val_dice    = 0.0
    patience_counter = 0
    best_epoch       = 0
    train_history    = []
    val_history      = []

    print(f"\n{'='*70}")
    print("Starting Standalone Training  [student_net  --  NO KD]")
    print(f"{'='*70}\n")
    t_start = time.time()

    for epoch in range(1, opt.epoch + 1):
        t_epoch = time.time()

        lr = get_lr(epoch - 1, opt.lr, opt.warmup_epochs,
                    opt.epoch, opt.min_lr_ratio)
        for pg in optimizer.param_groups:
            pg['lr'] = lr

        try:
            train_loss, train_ld, train_metrics = train_one_epoch(
                train_loader, model, optimizer, criterion,
                metric_tracker, epoch, total_step)

            val_loss, val_ld, val_metrics = validate(
                val_loader, model, criterion, metric_tracker)

            val_dice = val_metrics['mean']['Dice']
            val_iou  = val_metrics['mean']['IoU']

            train_history.append({'loss': train_loss, 'metrics': train_metrics})
            val_history.append({'loss': val_loss,     'metrics': val_metrics})

            epoch_t = time.time() - t_epoch
            print(f"\n  -- Epoch {epoch} summary  ({epoch_t:.0f}s)  "
                  f"LR={lr:.2e} --")
            print(f"  Train loss : {train_loss:.4f}  |  "
                  + '  '.join(f'{k}: {v:.4f}' for k, v in train_ld.items()))
            print(f"  Val   loss : {val_loss:.4f}  "
                  f"Dice: {val_dice:.4f}  IoU: {val_iou:.4f}  |  "
                  + '  '.join(f'{k}: {v:.4f}' for k, v in val_ld.items()))
            metric_tracker.print_table(val_metrics,
                                       header='Val metrics (per class):')

            saved = []
            if val_dice > best_val_dice:
                best_val_dice    = val_dice
                best_epoch       = epoch
                patience_counter = 0
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': val_loss, 'val_dice': val_dice,
                    'val_iou': val_iou,   'val_metrics': val_metrics,
                    'use_mixstyle': opt.use_mixstyle,
                    'num_disease_classes': NUM_CLASSES,
                    'kd_used': False, 'lr': lr,
                    'loss': 'Dice+BCE',
                }, os.path.join(save_path,
                                f"{opt.trained_model_name}_best_dice.pth"))
                saved.append(f'best_dice={val_dice:.4f}')
            else:
                patience_counter += 1

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': val_loss, 'val_dice': val_dice,
                    'val_iou': val_iou,   'val_metrics': val_metrics,
                    'use_mixstyle': opt.use_mixstyle,
                    'num_disease_classes': NUM_CLASSES,
                    'kd_used': False, 'lr': lr,
                    'loss': 'Dice+BCE',
                }, os.path.join(save_path,
                                f"{opt.trained_model_name}_best_loss.pth"))
                saved.append(f'best_loss={val_loss:.4f}')

            if saved:
                print(f"\n  Saved: {' | '.join(saved)}")
            else:
                print(f"\n  No improvement  [{patience_counter}/{opt.patience}]"
                      f"  best epoch={best_epoch}  "
                      f"best_dice={best_val_dice:.4f}")

            # Periodic cleanup (keeps model alive)
            if epoch % opt.clean_every == 0:
                print(f"\n  [Epoch {epoch}] Scheduled memory cleanup:")
                full_memory_cleanup()

            if patience_counter >= opt.patience:
                print(f"\nEarly stopping at epoch {epoch}.")
                break

        except KeyboardInterrupt:
            print("\nInterrupted -- saving emergency checkpoint ...")
            torch.save({'epoch': epoch,
                        'model_state_dict': model.state_dict()},
                       os.path.join(save_path,
                                    f"emergency_epoch_{epoch}.pth"))
            # Full release on interrupt too
            full_release(model, optimizer, criterion,
                         train_loader, val_loader)
            sys.exit(0)

        except Exception as e:
            import traceback
            print(f"\nCRITICAL ERROR epoch {epoch}: {e}")
            traceback.print_exc()
            continue

    # ── Save history ──────────────────────────────────────────────────────
    total_t = time.time() - t_start
    print(f"\nTraining complete in {total_t/3600:.2f} h")
    print(f"   Best epoch    : {best_epoch}")
    print(f"   Best val Dice : {best_val_dice:.4f}")
    print(f"   Best val loss : {best_val_loss:.4f}")
    print(f"\n   Checkpoint    : {opt.trained_model_name}_best_dice.pth")

    torch.save({
        'train_history': train_history, 'val_history': val_history,
        'best_epoch': best_epoch, 'best_val_dice': best_val_dice,
        'best_val_loss': best_val_loss, 'total_training_time': total_t,
        'class_names': CLASS_NAMES, 'kd_used': False,
        'loss': 'Dice+BCE',
    }, os.path.join(save_path, 'training_history.pth'))
    print(f"   History saved : {save_path}training_history.pth")

    # ── FULL MEMORY RELEASE  ← fixes PyCharm freezing issue ──────────────
    full_release(model, optimizer, criterion, train_loader, val_loader)


if __name__ == '__main__':
    main()