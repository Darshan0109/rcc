"""Loading the MPUH PyRadiomics exports, labels, shared-scan audit and cohort helpers."""
from pathlib import Path

import numpy as np
import pandas as pd

from rcc import config as cfg
from rcc.state import S
from rcc.features import cols_named


def label_from_stem(stem: str):
    """Return (label, matched_token). label 1 = ccRCC, 0 = non-ccRCC."""
    s = stem.lower().replace(" ", "")
    for tok in cfg.NCC_TOKENS:                 # negatives first — order is the whole fix
        if tok in s:
            return 0, tok
    if "ccrcc" in s or "clearcell" in s:
        return 1, "ccrcc"
    return None, None                      # unrecognised -> surfaced, not guessed


def parse_pyradiomics_csv(filepath: Path) -> dict:
    try:
        df = pd.read_csv(filepath, header=0)
    except Exception:
        df = pd.read_csv(filepath, header=None)
    # Select by NAME where the header is standard, falling back to the first four
    # columns otherwise. Multi-segment exports carry extra value columns, and a
    # `-4:` slice would shift the whole frame left.
    KEY = ["Image type", "Feature Class", "Feature Name"]
    cols = [str(c).strip() for c in df.columns]
    df.columns = cols
    if all(k in cols for k in KEY):
        seg = [c for c in cols if c not in KEY]
        if not seg:
            raise ValueError(f"{filepath.name}: no segment/value column")
        df = df[KEY + [seg[0]]]                  # segment 1 is the index tumour
        if len(seg) > 1:
            S.MULTI_SEGMENT.append((filepath.name, len(seg), seg[0]))
    else:
        df = df.iloc[:, [0, 1, 2, 3]]
    df.columns = ["image_type", "feature_class", "feature_name", "value"]
    df = df[df["image_type"].astype(str).str.strip().str.lower() != "diagnostics"]
    feats = {}
    for _, row in df.iterrows():
        key = (f"{str(row['image_type']).strip()}__"
               f"{str(row['feature_class']).strip()}__"
               f"{str(row['feature_name']).strip()}")
        try:
            v = float(str(row["value"]).strip())
            if np.isnan(v) or np.isinf(v):
                v = np.nan
        except (ValueError, TypeError):
            v = np.nan
        feats[key] = v
    return feats


def image_hash(filepath: Path) -> str:
    d = pd.read_csv(filepath, header=0).iloc[:, :4]
    d.columns = ["it", "cl", "nm", "v"]
    m = d[(d.it == "diagnostics") & (d.cl == "Image-original") & (d.nm == "Hash")]
    return str(m.v.iloc[0]) if len(m) else filepath.stem      # no hash -> unique


def load_from_folder(folder_path: str, verbose=True):
    folder = Path(folder_path)
    assert folder.exists(), f"[ERROR] Folder not found: {folder_path}"
    files = sorted(folder.glob("*.csv"))
    assert files, f"[ERROR] No CSV files in {folder_path}"

    records, labels, pids, unknown, hashes = [], [], [], [], []
    for f in files:
        lab, tok = label_from_stem(f.stem)
        if lab is None:
            unknown.append(f.name); continue
        records.append(parse_pyradiomics_csv(f))
        labels.append(lab); pids.append(f.stem); hashes.append(image_hash(f))

    master = pd.DataFrame(records); master.index = pids
    y = np.array(labels)

    if verbose:
        print(f"[LOAD] {len(files)} CSVs found, {len(y)} parsed\n")
        print(f"{'label':>6}  filename")
        print("-" * 60)
        for p, l in zip(pids, y):
            print(f"{l:>6}  {p}")
        print("-" * 60)

    if unknown:
        print(f"\n[!!] {len(unknown)} files could not be labelled: {unknown[:10]}")

    if S.MULTI_SEGMENT:
        print(f"\n[SEGMENTS] {len(S.MULTI_SEGMENT)} file(s) carry >1 segment; used the first:")
        for fn, k, used in S.MULTI_SEGMENT:
            print(f"   {fn}: {k} segments -> {used}")
        print("   Confirm the chosen segment is the index tumour before publishing.")

    print(f"\n[LOAD] matrix {master.shape} | ccRCC={int((y==1).sum())} "
          f"non-ccRCC={int((y==0).sum())} | missing cells={int(master.isna().sum().sum())}")
    return master, y, master.columns.tolist(), pids, np.array(hashes)


def scan_audit(folder):
    from collections import defaultdict
    img, meta = defaultdict(list), {}
    for f in sorted(Path(folder).glob("*.csv")):
        d = pd.read_csv(f, header=0).iloc[:, [0, 1, 2, 3]]
        d.columns = ["it", "cl", "nm", "v"]
        dg = d[d.it == "diagnostics"]
        pick = lambda c, n: (dg[(dg.cl == c) & (dg.nm == n)].v.iloc[0]
                             if len(dg[(dg.cl == c) & (dg.nm == n)]) else None)
        h = pick("Image-original", "Hash")
        img[h].append(f.stem)
        meta[f.stem] = {"mask_voxels": pick("Mask-original", "VoxelNum"),
                        "mask_centre": pick("Mask-original", "CenterOfMassIndex")}
    dups = {h: v for h, v in img.items() if len(v) > 1}
    print(f"files: {sum(len(v) for v in img.values())} | unique source scans: {len(img)}")
    if not dups:
        print("no shared scans."); return meta
    print(f"\n[!!] {len(dups)} scan(s) used by more than one file:")
    for h, group in dups.items():
        print(f"\n  scan {h[:12]}")
        for g in group:
            print(f"    {g:<24} voxels={meta[g]['mask_voxels']:<8} "
                  f"centre={meta[g]['mask_centre']}")
    print("\nNear-identical voxel counts AND centres => same lesion segmented twice.")
    print("Different centres => separate lesions, but still one patient.")
    return meta


def _med_iqr(v):
    v = v[np.isfinite(v)]
    return f"{np.median(v):.1f} ({np.percentile(v, 25):.1f}-{np.percentile(v, 75):.1f})"


def _feat(cls, name):
    c = cols_named([(cls, name)])
    return S.X_all[:, c[0]] if c else None
