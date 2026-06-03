import os
from PIL import Image
import torch
import torch.utils.data as data
import torchvision.transforms as transforms
import random
import numpy as np
from PIL import ImageEnhance, ImageFilter
import cv2
from scipy.ndimage import gaussian_filter, map_coordinates


# ============================================================================
# Class Definitions
# ============================================================================

CLASS_NAMES = [
    'Adenocarcinoma',
    'High-grade IN',
    'Low-grade IN',
    'Normal',
    'Polyp',
    'Serrated adenoma',
]
NUM_CLASSES  = len(CLASS_NAMES)
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}


# ============================================================================
# Augmentation Classes
# ============================================================================

class RandomColorJitter:
    def __init__(self, brightness=0.4, contrast=0.4, saturation=0.4, hue=0.15, p=0.8):
        self.brightness = brightness
        self.contrast   = contrast
        self.saturation = saturation
        self.hue        = hue
        self.p          = p

    def __call__(self, image, mask):
        if random.random() > self.p:
            return image, mask
        if random.random() > 0.5:
            f = random.uniform(1 - self.brightness, 1 + self.brightness)
            image = ImageEnhance.Brightness(image).enhance(f)
        if random.random() > 0.5:
            f = random.uniform(1 - self.contrast, 1 + self.contrast)
            image = ImageEnhance.Contrast(image).enhance(f)
        if random.random() > 0.5:
            f = random.uniform(1 - self.saturation, 1 + self.saturation)
            image = ImageEnhance.Color(image).enhance(f)
        if random.random() > 0.5:
            image_np = np.array(image)
            hsv = cv2.cvtColor(image_np, cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv[:, :, 0] += random.uniform(-self.hue * 180, self.hue * 180)
            hsv[:, :, 0]  = np.clip(hsv[:, :, 0], 0, 179)
            image = Image.fromarray(cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB))
        return image, mask


class RandomGammaCorrection:
    def __init__(self, gamma_range=(0.5, 2.0), p=0.5):
        self.gamma_range = gamma_range
        self.p = p

    def __call__(self, image, mask):
        if random.random() < self.p:
            gamma    = random.uniform(*self.gamma_range)
            image_np = np.array(image).astype(np.float32) / 255.0
            image    = Image.fromarray((np.power(image_np, gamma) * 255).astype(np.uint8))
        return image, mask


class RandomColorCast:
    def __init__(self, intensity=0.25, p=0.4):
        self.intensity = intensity
        self.p = p

    def __call__(self, image, mask):
        if random.random() < self.p:
            image_np = np.array(image).astype(np.float32)
            cast     = np.random.uniform(1 - self.intensity, 1 + self.intensity, 3)
            image    = Image.fromarray(np.clip(image_np * cast, 0, 255).astype(np.uint8))
        return image, mask


class ElasticTransform:
    def __init__(self, alpha=30, sigma=5, p=0.3):
        self.alpha = alpha
        self.sigma = sigma
        self.p     = p

    def __call__(self, image, mask):
        if random.random() < self.p:
            image_np = np.array(image)
            mask_np  = np.array(mask)
            shape    = image_np.shape[:2]
            dx = gaussian_filter((np.random.rand(*shape) * 2 - 1), self.sigma) * self.alpha
            dy = gaussian_filter((np.random.rand(*shape) * 2 - 1), self.sigma) * self.alpha
            x, y    = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
            indices = (y + dy).reshape(-1), (x + dx).reshape(-1)
            distorted = np.stack([
                map_coordinates(image_np[:, :, c], indices,
                                order=1, mode='reflect').reshape(shape)
                for c in range(3)
            ], axis=-1)
            dist_mask = map_coordinates(mask_np, indices,
                                        order=0, mode='reflect').reshape(shape)
            image = Image.fromarray(distorted.astype(np.uint8))
            mask  = Image.fromarray(dist_mask.astype(np.uint8))
        return image, mask


class RandomSpecularReflection:
    def __init__(self, num_spots_range=(1, 3), p=0.3):
        self.num_spots_range = num_spots_range
        self.p = p

    def __call__(self, image, mask):
        if random.random() < self.p:
            image_np = np.array(image).astype(np.float32)
            h, w     = image_np.shape[:2]
            for _ in range(random.randint(*self.num_spots_range)):
                cx, cy = random.randint(0, w-1), random.randint(0, h-1)
                r      = random.randint(20, 60)
                y, x   = np.ogrid[:h, :w]
                spot   = np.exp(-((x-cx)**2 + (y-cy)**2) / (2*r**2))
                image_np = image_np*(1 - spot[..., None]*0.8) + 255*spot[..., None]*0.8
            image = Image.fromarray(np.clip(image_np, 0, 255).astype(np.uint8))
        return image, mask


class RandomShadow:
    def __init__(self, intensity_range=(0.3, 0.7), p=0.4):
        self.intensity_range = intensity_range
        self.p = p

    def __call__(self, image, mask):
        if random.random() < self.p:
            image_np = np.array(image).astype(np.float32)
            h, w     = image_np.shape[:2]
            shadow   = np.ones((h, w), dtype=np.float32)
            pts      = [(random.randint(0, w-1), random.randint(0, h-1))
                        for _ in range(random.randint(3, 6))]
            cv2.fillPoly(shadow, [np.array(pts)],
                         random.uniform(*self.intensity_range))
            shadow   = gaussian_filter(shadow, sigma=50)
            image_np = image_np * shadow[..., None]
            image    = Image.fromarray(np.clip(image_np, 0, 255).astype(np.uint8))
        return image, mask


# ── Geometric helpers ─────────────────────────────────────────────────────────

def cv_random_flip(img, label):
    if random.random() > 0.5:
        img   = img.transpose(Image.FLIP_LEFT_RIGHT)
        label = label.transpose(Image.FLIP_LEFT_RIGHT)
    return img, label


def randomRotation(image, label, degrees=30):
    if random.random() > 0.7:
        angle = random.uniform(-degrees, degrees)
        image = image.rotate(angle, Image.BICUBIC)
        label = label.rotate(angle, Image.NEAREST)
    return image, label


def randomCrop(image, label, crop_ratio=0.85):
    if random.random() > 0.5:
        w, h      = image.size
        cw, ch    = int(w*crop_ratio), int(h*crop_ratio)
        left, top = random.randint(0, w-cw), random.randint(0, h-ch)
        image = image.crop((left, top, left+cw, top+ch)).resize((w, h), Image.BICUBIC)
        label = label.crop((left, top, left+cw, top+ch)).resize((w, h), Image.NEAREST)
    return image, label


def randomScale(image, label, scale_range=(0.75, 1.25)):
    if random.random() > 0.5:
        scale  = random.uniform(*scale_range)
        w, h   = image.size
        nw, nh = int(w*scale), int(h*scale)
        image  = image.resize((nw, nh), Image.BICUBIC)
        label  = label.resize((nw, nh), Image.NEAREST)
        if scale > 1.0:
            l, t  = (nw-w)//2, (nh-h)//2
            image = image.crop((l, t, l+w, t+h))
            label = label.crop((l, t, l+w, t+h))
        else:
            from torchvision.transforms import functional as TF
            pw, ph = (w-nw)//2, (h-nh)//2
            image  = TF.pad(image, (pw, ph, w-nw-pw, h-nh-ph))
            label  = TF.pad(label, (pw, ph, w-nw-pw, h-nh-ph))
    return image, label


def randomGaussianNoise(image, std_range=(5, 25)):
    if random.random() > 0.5:
        image_np = np.array(image).astype(np.float32)
        noise    = np.random.normal(0, random.uniform(*std_range), image_np.shape)
        image    = Image.fromarray(np.clip(image_np + noise, 0, 255).astype(np.uint8))
    return image


def randomBlur(image):
    if random.random() > 0.5:
        if random.choice(['gaussian', 'motion']) == 'gaussian':
            image = image.filter(ImageFilter.GaussianBlur(random.choice([1, 2, 3])))
        else:
            size   = random.choice([3, 5, 7])
            kernel = np.zeros((size, size))
            kernel[size//2, :] = np.ones(size) / size
            image  = Image.fromarray(cv2.filter2D(np.array(image), -1, kernel))
    return image


# ============================================================================
# Dataset
# ============================================================================

class MultiClassBinarySegDataset(data.Dataset):
    """
    Single binary segmentation model that receives the class label as input.

    Directory layout:
        {root}/{split}/{ClassName}/images/   ← RGB  (.jpg / .png)
        {root}/{split}/{ClassName}/masks/    ← Binary masks  (0 or 255)

    __getitem__ returns:
        image      FloatTensor [3, H, W]   normalised RGB
        mask       FloatTensor [1, H, W]   binary {0.0, 1.0}
        class_idx  LongTensor  scalar      0 … NUM_CLASSES-1
    """

    IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}

    def __init__(self, root, split, trainsize,
                 mode='train', augmentation_level='light'):
        self.trainsize = trainsize
        self.mode      = mode

        self.images    = []
        self.masks     = []
        self.class_ids = []

        split_dir = os.path.join(root, split)
        for cls_name in CLASS_NAMES:
            cls_idx  = CLASS_TO_IDX[cls_name]
            img_dir  = os.path.join(split_dir, cls_name, 'image')
            mask_dir = os.path.join(split_dir, cls_name, 'label')

            if not os.path.isdir(img_dir) or not os.path.isdir(mask_dir):
                print(f"  [WARN] '{cls_name}' not found in '{split}' – skipped.")
                continue

            img_stems  = {os.path.splitext(f)[0]: f
                          for f in os.listdir(img_dir)
                          if os.path.splitext(f)[1].lower() in self.IMG_EXTS}
            mask_stems = {os.path.splitext(f)[0]: f
                          for f in os.listdir(mask_dir)
                          if os.path.splitext(f)[1].lower() in self.IMG_EXTS}
            common = sorted(img_stems.keys() & mask_stems.keys())

            if not common:
                print(f"  [WARN] No matched image/mask pairs for '{cls_name}' – skipped.")
                continue

            for stem in common:
                self.images.append(os.path.join(img_dir,  img_stems[stem]))
                self.masks.append( os.path.join(mask_dir, mask_stems[stem]))
                self.class_ids.append(cls_idx)

        self.size = len(self.images)
        print(f"\n[{split.upper()}] {self.size} total samples  |  "
              f"mode={mode}  |  aug={augmentation_level}")
        for cls_name in CLASS_NAMES:
            n = self.class_ids.count(CLASS_TO_IDX[cls_name])
            print(f"    {cls_name:<22s}: {n:>4d} samples")

        # ── Augmentation ─────────────────────────────────────────────────
        if mode == 'train':
            if augmentation_level == 'aggressive':
                self.color_aug    = RandomColorJitter(0.4, 0.4, 0.4, 0.15, p=0.8)
                self.gamma_aug    = RandomGammaCorrection((0.5, 2.0), p=0.5)
                self.colorcast    = RandomColorCast(0.25, p=0.4)
                self.elastic_aug  = ElasticTransform(30, 5, p=0.3)
                self.specular_aug = RandomSpecularReflection((1, 3), p=0.3)
                self.shadow_aug   = RandomShadow((0.3, 0.7), p=0.4)
            elif augmentation_level == 'medium':
                self.color_aug    = RandomColorJitter(0.3, 0.3, 0.3, 0.1, p=0.7)
                self.gamma_aug    = RandomGammaCorrection((0.7, 1.5), p=0.4)
                self.colorcast    = RandomColorCast(0.15, p=0.3)
                self.elastic_aug  = None
                self.specular_aug = RandomSpecularReflection((1, 2), p=0.2)
                self.shadow_aug   = RandomShadow((0.4, 0.7), p=0.3)
            else:  # light
                self.color_aug    = RandomColorJitter(0.2, 0.2, 0.2, 0.05, p=0.5)
                self.gamma_aug    = None
                self.colorcast    = None
                self.elastic_aug  = None
                self.specular_aug = None
                self.shadow_aug   = None
        else:
            self.color_aug = self.gamma_aug = self.colorcast = None
            self.elastic_aug = self.specular_aug = self.shadow_aug = None

        # ── Transforms ───────────────────────────────────────────────────
        self.img_transform = transforms.Compose([
            transforms.Resize((trainsize, trainsize)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                  [0.229, 0.224, 0.225]),
        ])
        self.mask_transform = transforms.Compose([
            transforms.Resize((trainsize, trainsize),
                               interpolation=transforms.InterpolationMode.NEAREST),
            transforms.ToTensor(),   # [1, H, W] float in [0, 1]
        ])

    # ── Helpers ───────────────────────────────────────────────────────────

    def _load_rgb(self, path):
        with open(path, 'rb') as f:
            return Image.open(f).convert('RGB')

    def _load_mask(self, path):
        with open(path, 'rb') as f:
            return Image.open(f).convert('L')

    # ── Core ──────────────────────────────────────────────────────────────

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        image     = self._load_rgb(self.images[index])
        mask      = self._load_mask(self.masks[index])
        class_idx = self.class_ids[index]

        if self.mode == 'train':
            if self.color_aug:    image, mask = self.color_aug(image, mask)
            if self.gamma_aug:    image, mask = self.gamma_aug(image, mask)
            if self.colorcast:    image, mask = self.colorcast(image, mask)
            image, mask = cv_random_flip(image, mask)
            image, mask = randomRotation(image, mask, degrees=30)
            image, mask = randomCrop(image, mask, crop_ratio=0.85)
            image, mask = randomScale(image, mask, scale_range=(0.75, 1.25))
            if self.elastic_aug:  image, mask = self.elastic_aug(image, mask)
            if self.specular_aug: image, mask = self.specular_aug(image, mask)
            if self.shadow_aug:   image, mask = self.shadow_aug(image, mask)
            image = randomGaussianNoise(image)
            image = randomBlur(image)

        image_t   = self.img_transform(image)           # [3, H, W]
        mask_t    = self.mask_transform(mask)           # [1, H, W]  float
        mask_t    = (mask_t > 0.5).float()             # robustly binarise
        class_t   = torch.tensor(class_idx, dtype=torch.long)  # scalar

        return image_t, mask_t, class_t


# ============================================================================
# DataLoader factory
# ============================================================================

def get_loader(root, split, batchsize, trainsize,
               mode='train', augmentation_level='light',
               shuffle=True, num_workers=0, pin_memory=False):
    """
    Returns a DataLoader that yields:
        images    [B, 3, H, W]   normalised float
        masks     [B, 1, H, W]   binary float {0, 1}
        class_ids [B]            LongTensor class indices

    Args:
        root               dataset root  (contains train/ val/ test/)
        split              'train' | 'val' | 'test'
        batchsize          batch size
        trainsize          spatial resolution  (square)
        mode               'train' | 'val' | 'test'
        augmentation_level 'light' | 'medium' | 'aggressive'
    """
    dataset = MultiClassBinarySegDataset(
        root=root, split=split, trainsize=trainsize,
        mode=mode, augmentation_level=augmentation_level,
    )
    return data.DataLoader(
        dataset,
        batch_size  = batchsize,
        shuffle     = shuffle if mode == 'train' else False,
        num_workers = num_workers,
        pin_memory  = pin_memory,
        drop_last   = (mode == 'train'),
    )


# ============================================================================
# Test-time iterator
# ============================================================================

class TestDataset:
    """
    Sequential sample iterator for inference / per-class evaluation.

    Usage:
        ds = TestDataset(root='./dataset', split='test', testsize=224)
        for _ in range(ds.size):
            image_t, class_t, gt_pil, name, cls_name = ds.load_data()
            # image_t : [1, 3, H, W]
            # class_t : [1]  LongTensor
            # gt_pil  : PIL Image (L) or None
    """

    IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}

    def __init__(self, root, split, testsize):
        self.testsize = testsize
        self.items    = []   # (img_path, mask_path|None, cls_name, cls_idx)

        split_dir = os.path.join(root, split)
        for cls_name in CLASS_NAMES:
            cls_idx  = CLASS_TO_IDX[cls_name]
            img_dir  = os.path.join(split_dir, cls_name, 'image')
            mask_dir = os.path.join(split_dir, cls_name, 'label')
            if not os.path.isdir(img_dir):
                continue
            for f in sorted(os.listdir(img_dir)):
                if os.path.splitext(f)[1].lower() not in self.IMG_EXTS:
                    continue
                stem = os.path.splitext(f)[0]
                mask_path = self._find(mask_dir, stem)
                self.items.append((os.path.join(img_dir, f),
                                   mask_path, cls_name, cls_idx))

        self.size  = len(self.items)
        self.index = 0
        print(f"[TEST] {self.size} samples ready.")

        self.img_transform = transforms.Compose([
            transforms.Resize((testsize, testsize)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                  [0.229, 0.224, 0.225]),
        ])

    def _find(self, folder, stem):
        for ext in self.IMG_EXTS:
            p = os.path.join(folder, stem + ext)
            if os.path.isfile(p):
                return p
        return None

    def load_data(self):
        img_path, mask_path, cls_name, cls_idx = self.items[self.index]
        self.index = (self.index + 1) % self.size

        with open(img_path, 'rb') as f:
            image_t = self.img_transform(
                Image.open(f).convert('RGB')
            ).unsqueeze(0)                                    # [1,3,H,W]

        class_t = torch.tensor(cls_idx, dtype=torch.long).unsqueeze(0)  # [1]

        gt = None
        if mask_path:
            with open(mask_path, 'rb') as f:
                gt = Image.open(f).convert('L')

        name = os.path.splitext(os.path.basename(img_path))[0] + '.png'
        return image_t, class_t, gt, name, cls_name


# ============================================================================
# Sanity check
# ============================================================================

if __name__ == '__main__':
    root = './dataset'
    print("=" * 60)
    print("MultiClassBinarySegDataset – Sanity Check")
    print("=" * 60)

    for split, mode, aug in [('train', 'train', 'medium'),
                              ('val',   'val',   'light')]:
        if not os.path.isdir(os.path.join(root, split)):
            print(f"  Skipping '{split}' – path not found.")
            continue
        loader = get_loader(root, split=split, batchsize=4,
                            trainsize=224, mode=mode,
                            augmentation_level=aug)
        images, masks, class_ids = next(iter(loader))
        print(f"\n[{split}]")
        print(f"  images    : {tuple(images.shape)}")
        print(f"  masks     : {tuple(masks.shape)}  unique={masks.unique().tolist()}")
        print(f"  class_ids : {class_ids.tolist()}  "
              f"→ {[CLASS_NAMES[i] for i in class_ids.tolist()]}")