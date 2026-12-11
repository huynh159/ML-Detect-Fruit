"""Convert YOLOv8 dataset (dataset/, formerly dataset_pbl4) to ImageFolder layout for MobileNetV2.

Output: dataset_mobilenetv2/{train,valid,test}/<class_name>/<image>.jpg
Images with missing/empty labels or multiple distinct classes are skipped.
"""
import os, shutil, sys, collections, yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = next(p for p in (os.path.join(ROOT, "dataset"), os.path.join(ROOT, "dataset_pbl4")) if os.path.isdir(p))
DST = os.path.join(ROOT, "dataset_mobilenetv2")

names = yaml.safe_load(open(os.path.join(SRC, "data.yaml"), encoding="utf-8"))["names"]
if os.path.exists(DST):
    sys.exit(f"{DST} already exists - delete it first to regenerate.")

for split in ["train", "valid", "test"]:
    counts, skipped = collections.Counter(), collections.Counter()
    for name in names.values():
        os.makedirs(os.path.join(DST, split, name), exist_ok=True)
    for img in sorted(os.listdir(os.path.join(SRC, split, "images"))):
        lab = os.path.join(SRC, split, "labels", os.path.splitext(img)[0] + ".txt")
        if not os.path.exists(lab):
            skipped["no_label"] += 1; continue
        cls = {int(l.split()[0]) for l in open(lab) if l.strip()}
        if not cls:
            skipped["empty_label"] += 1; continue
        if len(cls) > 1:
            skipped["multi_class"] += 1; continue
        name = names[cls.pop()]
        shutil.copy2(os.path.join(SRC, split, "images", img), os.path.join(DST, split, name, img))
        counts[name] += 1
    print(f"[{split}] kept={sum(counts.values())} skipped={dict(skipped)} "
          f"min/max per class={min(counts.values()) if counts else 0}/{max(counts.values())} "
          f"empty classes={[n for n in names.values() if counts[n] == 0]}")
