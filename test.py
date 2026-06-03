
import torch
import torch.nn.functional as F
import numpy as np
import os
import argparse
from tqdm import tqdm
import imageio
import json
import cv2
from collections import defaultdict

from model.student_net import student_net
from data import TestDataset, CLASS_NAMES, NUM_CLASSES, CLASS_TO_IDX


# ============================================================================
# Post-processing
# ============================================================================

def postprocess_prediction(pred_prob, threshold=0.5, min_size=200):
    binary = (pred_prob > threshold).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN,  kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8)

    cleaned   = np.zeros_like(binary)
    n_removed = 0
    n_kept    = 0
    for i in range(1, n_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_size:
            cleaned[labels == i] = 1
            n_kept    += 1
        else:
            n_removed += 1
    return cleaned, n_removed, n_kept


# ============================================================================
# Metrics
# ============================================================================

def compute_all_metrics(gt, pred):
    gt   = (gt   > 0.5).astype(np.float32).ravel()
    pred = (pred > 0.5).astype(np.float32).ravel()

    tp = np.sum(gt * pred)
    fp = np.sum((1 - gt) * pred)
    fn = np.sum(gt * (1 - pred))

    dice       = (2 * tp)               / (2 * tp + fp + fn + 1e-6)
    iou        = tp                     / (tp + fp + fn + 1e-6)
    precision  = tp                     / (tp + fp + 1e-6)
    recall     = tp                     / (tp + fn + 1e-6)
    f2         = 5 * precision * recall / (4 * precision + recall + 1e-6)
    conformity = 1.0 - (fp + fn)        / (tp + fp + fn + 1e-6)

    return dict(dice=dice, iou=iou, precision=precision,
                recall=recall, f2=f2, conformity=conformity)


# ============================================================================
# Per-class accumulator
# ============================================================================

class PerClassAccumulator:
    def __init__(self):
        self.records = defaultdict(list)

    def update(self, cls_name, metrics_dict):
        self.records[cls_name].append(metrics_dict)

    def compute(self):
        summary    = {}
        all_values = defaultdict(list)

        for cls_name in CLASS_NAMES:
            records = self.records.get(cls_name, [])
            if not records:
                summary[cls_name] = {}
                continue
            cls_summary = {}
            for key in records[0].keys():
                vals = [r[key] for r in records]
                cls_summary[key] = {
                    'mean': float(np.mean(vals)),
                    'std':  float(np.std(vals)),
                    'n':    len(vals),
                }
                all_values[key].extend(vals)
            summary[cls_name] = cls_summary

        overall = {k: float(np.mean(v)) for k, v in all_values.items()}
        return summary, overall

    def print_table(self, summary, overall, model_tag='student_net'):
        keys   = ['dice', 'iou', 'conformity', 'precision', 'recall']
        header = f"  {'Class':<22s}" + \
                 "".join(f"  {k.capitalize()[:8]:>9}" for k in keys)
        sep    = "  " + "-"*22 + ("  " + "-"*9) * len(keys)

        print(f"\n  {'='*80}")
        print(f"  Per-class Test Results  [{model_tag}]")
        print(f"  {'='*80}")
        print(header)
        print(sep)

        for cls_name in CLASS_NAMES:
            if not summary.get(cls_name):
                print(f"  {cls_name:<22s}  (no samples)")
                continue
            row = f"  {cls_name:<22s}"
            for k in keys:
                row += f"  {summary[cls_name][k]['mean']:>9.4f}"
            n = list(summary[cls_name].values())[0]['n']
            row += f"  (n={n})"
            print(row)

        print(sep)
        row = f"  {'MEAN (all classes)':<22s}"
        for k in keys:
            row += f"  {overall.get(k, 0):>9.4f}"
        print(row)
        print(f"  {'='*80}\n")


# ============================================================================
# Test loop
# ============================================================================

def test_model(model, test_ds, save_root, opt, device):
    accumulator   = PerClassAccumulator()
    total_removed = 0
    total_kept    = 0

    model.eval()
    with torch.no_grad():
        for _ in tqdm(range(test_ds.size), desc="Testing", ncols=80):
            image_t, class_t, gt_pil, name, cls_name = test_ds.load_data()

            if gt_pil is None:
                continue

            gt_np = np.array(gt_pil, dtype=np.float32)
            gt_np = gt_np / (gt_np.max() + 1e-8)

            image_t = image_t.to(device)
            class_t = class_t.to(device)

            # Standard forward only -- boundary head NOT used at test time
            pred_t = model(image_t, class_t)
            pred_t = F.interpolate(pred_t, size=gt_np.shape,
                                   mode='bilinear', align_corners=False)
            pred_prob = pred_t.cpu().numpy().squeeze()

            pred_bin, n_removed, n_kept = postprocess_prediction(
                pred_prob, threshold=opt.threshold, min_size=opt.min_size)
            total_removed += n_removed
            total_kept    += n_kept

            metrics = compute_all_metrics(gt_np, pred_bin)
            accumulator.update(cls_name, metrics)

            cls_save_dir = os.path.join(save_root, cls_name, 'predictions')
            os.makedirs(cls_save_dir, exist_ok=True)
            out_name = os.path.splitext(name)[0] + '.png'
            imageio.imwrite(os.path.join(cls_save_dir, out_name),
                            (pred_bin * 255).astype(np.uint8))

    print(f"\n  Post-processing summary:")
    print(f"    Regions kept    : {total_kept}")
    print(f"    Regions removed : {total_removed}  (< {opt.min_size} px)")

    summary, overall = accumulator.compute()
    return summary, overall, accumulator


# ============================================================================
# Entry point
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Test student_net on EBHI multi-class segmentation')

    parser.add_argument('--model_path',  type=str,
                        default='./trained_models/student_net_no_kd/student_no_kd_model_lr2_best_dice.pth',
                        help='Path to checkpoint. '
                             'Use student_kd_model.pth for KD-trained version.')
    parser.add_argument('--data_root',   type=str,   default='./dataset/EBHI')
    parser.add_argument('--split',       type=str,   default='test',
                        choices=['train', 'val', 'test'])
    parser.add_argument('--output_dir',  type=str,
                        default='./test_results/student_net/')
    parser.add_argument('--testsize',            type=int,   default=224)
    parser.add_argument('--num_classes',         type=int,   default=1)
    parser.add_argument('--num_disease_classes', type=int,   default=NUM_CLASSES)
    parser.add_argument('--use_mixstyle',        type=int,   default=1)
    parser.add_argument('--threshold',           type=float, default=0.5)
    parser.add_argument('--min_size',            type=int,   default=200)

    opt    = parser.parse_args()
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    # ── Detect KD vs no-KD from checkpoint ───────────────────────────────
    print(f'\nLoading checkpoint: {opt.model_path}')
    checkpoint       = torch.load(opt.model_path, map_location=device)
    state_dict       = checkpoint.get('model_state_dict', checkpoint)
    ckpt_disease_cls = checkpoint.get('num_disease_classes', opt.num_disease_classes)
    kd_used          = checkpoint.get('kd_config', None) is not None
    kd_config        = checkpoint.get('kd_config', {})
    model_tag        = 'student_net + KD' if kd_used else 'student_net  no KD'

    print('\n' + '='*60)
    print('  student_net  --  Multi-Class Binary Segmentation Test')
    print('='*60)
    print(f'  Model      : {opt.model_path}')
    print(f'  Regime     : {model_tag}')
    if kd_used:
        print(f'  KD teacher : {kd_config.get("teacher", "unknown")}')
        print(f'  KD config  : '
              f'w_seg={kd_config.get("w_seg")}  '
              f'w_soft={kd_config.get("w_soft")}  '
              f'w_feat={kd_config.get("w_feat")}  '
              f'T={kd_config.get("temperature")}')
    print(f'  Data root  : {opt.data_root}  (split={opt.split})')
    print(f'  Device     : {device}')
    print(f'  Threshold  : {opt.threshold}')
    print(f'  Min size   : {opt.min_size} px')
    print(f'  Classes    : {CLASS_NAMES}')
    print('='*60 + '\n')

    # ── Build model ───────────────────────────────────────────────────────
    model = student_net(
        num_channels=3,
        num_classes=opt.num_classes,
        num_disease_classes=ckpt_disease_cls,
        pretrained=False,
        use_mixstyle=bool(opt.use_mixstyle),
    )
    model.load_state_dict(state_dict, strict=False)
    model.to(device).eval()

    total_params = sum(p.numel() for p in model.parameters())
    print(f'  Parameters : {total_params:,}')
    print(f'  Model size : {total_params * 4 / 1e6:.2f} MB (FP32)')
    print(f'  vs teacher : {2_194_527 / total_params:.2f}x compression')
    print('  Model loaded\n')

    # ── Dataset ───────────────────────────────────────────────────────────
    test_ds = TestDataset(
        root=opt.data_root, split=opt.split, testsize=opt.testsize)

    if test_ds.size == 0:
        print('No test samples found. Check --data_root and --split.')
        return

    os.makedirs(opt.output_dir, exist_ok=True)
    summary, overall, accumulator = test_model(
        model, test_ds, opt.output_dir, opt, device)

    accumulator.print_table(summary, overall, model_tag=model_tag)

    # ── Save JSON ─────────────────────────────────────────────────────────
    results = {
        'config': {
            'model_path':  opt.model_path,
            'regime':      model_tag,
            'kd_used':     kd_used,
            'kd_config':   kd_config,
            'data_root':   opt.data_root,
            'split':       opt.split,
            'threshold':   opt.threshold,
            'min_size':    opt.min_size,
            'testsize':    opt.testsize,
            'num_params':  total_params,
        },
        'per_class': summary,
        'overall':   overall,
    }
    metrics_path = os.path.join(opt.output_dir, f'metrics_{opt.split}.json')
    with open(metrics_path, 'w') as f:
        json.dump(results, f, indent=4)
    print(f'  Metrics saved -> {metrics_path}')

    print('\n  -- Final Summary --')
    for k, v in overall.items():
        print(f'    {k:<15s}: {v:.4f}')
    print(f'\n  Predictions saved to: {opt.output_dir}')


if __name__ == '__main__':
    main()