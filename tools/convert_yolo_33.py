"""Create a 33-class YOLOv8 dataset from dataset/ (36 classes, formerly dataset_pbl4).

Merges 3 pairs of duplicate classes (same produce, near-identical images with conflicting labels):
    sweetcorn -> corn, capsicum -> bell pepper, jalepeno -> chilli pepper

Output: dataset_yolo33/{train,valid,test}/{images,labels} + data.yaml
Images are copied unchanged; only the class id (first number of each label line) is remapped.
"""
import os, shutil, sys, collections, yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = next(p for p in (os.path.join(ROOT, "dataset"), os.path.join(ROOT, "dataset_pbl4")) if os.path.isdir(p))
DST = os.path.join(ROOT, "dataset_yolo33")
MERGE_MAP = {"sweetcorn": "corn", "capsicum": "bell pepper", "jalepeno": "chilli pepper"}

old_names = yaml.safe_load(open(os.path.join(SRC, "data.yaml"), encoding="utf-8"))["names"]
old_names = [old_names[i] for i in range(len(old_names))]
new_names = sorted({MERGE_MAP.get(n, n) for n in old_names})
old2new = {i: new_names.index(MERGE_MAP.get(n, n)) for i, n in enumerate(old_names)}
assert len(new_names) == 33, new_names

if os.path.exists(DST):
    sys.exit(f"{DST} already exists - delete it first to regenerate.")

for split in ["train", "valid", "test"]:
    shutil.copytree(os.path.join(SRC, split, "images"), os.path.join(DST, split, "images"))
    src_lab, dst_lab = os.path.join(SRC, split, "labels"), os.path.join(DST, split, "labels")
    os.makedirs(dst_lab)
    objs = collections.Counter()
    for f in os.listdir(src_lab):
        out = []
        for line in open(os.path.join(src_lab, f)):
            p = line.split()
            if p:
                p[0] = str(old2new[int(p[0])])
                objs[new_names[int(p[0])]] += 1
                out.append(" ".join(p))
        with open(os.path.join(dst_lab, f), "w") as g:
            g.write("\n".join(out) + ("\n" if out else ""))
    print(f"[{split}] images={len(os.listdir(os.path.join(DST, split, 'images')))} "
          f"labels={len(os.listdir(dst_lab))} objects={sum(objs.values())} classes={len(objs)}")

with open(os.path.join(DST, "data.yaml"), "w", encoding="utf-8") as f:
    f.write("# 33 classes: merged sweetcorn->corn, capsicum->bell pepper, jalepeno->chilli pepper\n")
    yaml.safe_dump({"path": ".", "train": "train/images", "val": "valid/images", "test": "test/images",
                    "nc": len(new_names), "names": dict(enumerate(new_names))},
                   f, sort_keys=False, allow_unicode=True)
print("names:", new_names)
