"""Locate and load the MPUH cohort, audit shared scans and build the feature matrix."""
import glob
import json
import os
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from rcc import config as cfg
from rcc.state import S
from rcc.data import load_from_folder, scan_audit
from rcc.features import select_features
from rcc.steps._runner import step


@step()
def locate_mpuh_csvs():
    """Locate the MPUH PyRadiomics CSVs (Colab upload or Google Drive, folder or zip)."""
    try:
        from google.colab import drive
        if not os.path.exists("/content/drive/MyDrive"):
            drive.mount("/content/drive")
    except Exception:
        pass

    def _csv_dir(root, max_depth=4):
        # first folder under root holding at least 100 Patient*RCC.csv files
        root = Path(root)
        if not root.exists():
            return None
        for d, subdirs, files in os.walk(root):
            if Path(d).relative_to(root).parts.__len__() > max_depth or "kits_out" in d:
                subdirs[:] = []; continue
            if sum(f.startswith("Patient") and f.endswith("RCC.csv") for f in files) >= 100:
                return d
        return None

    found = next((d for r in cfg.ROOTS if (d := _csv_dir(r))), None)
    if not found:
        zips = [z for r in cfg.ROOTS for z in glob.glob(f"{r}/*.zip") + glob.glob(f"{r}/*/*.zip")
                if "rcc" in Path(z).name.lower() and "result" not in Path(z).name.lower()]
        if not zips:
            from google.colab import files
            print("No MPUH CSV folder or zip found. Upload the zip of PyRadiomics CSVs now.")
            zips = [f"/content/{n}" for n in files.upload()]
        for z in zips:
            with zipfile.ZipFile(z) as zf:
                zf.extractall("/content/mpuh_csv")
        found = _csv_dir("/content/mpuh_csv")
    assert found, "Could not find the MPUH CSVs (Patient<N>_ccRCC.csv / Patient<N>_ncRCC.csv)."
    cfg.DATA_DIR = found
    print("DATA_DIR =", cfg.DATA_DIR, "|", len(glob.glob(f"{cfg.DATA_DIR}/Patient*RCC.csv")), "CSV files")


@step()
def load_mpuh():
    """Load the MPUH feature files, label each case and check the cohort counts."""
    S.MULTI_SEGMENT = []          # files carrying more than one segment column

    S.master_df, S.y, raw_features, S.patient_ids, image_hashes = load_from_folder(cfg.DATA_DIR)

    # SANITY GATE
    S.n_cc, S.n_ncc, S.n_tot = int((S.y == 1).sum()), int((S.y == 0).sum()), len(S.y)
    problems = []
    if S.n_tot != cfg.EXPECT_TOTAL: problems.append(f"total {S.n_tot} != {cfg.EXPECT_TOTAL}")
    if S.n_cc  != cfg.EXPECT_CC:    problems.append(f"ccRCC {S.n_cc} != {cfg.EXPECT_CC}")
    if S.n_ncc != cfg.EXPECT_NCC:   problems.append(f"non-ccRCC {S.n_ncc} != {cfg.EXPECT_NCC}")
    if S.n_ncc < cfg.N_FOLDS * 2:   problems.append(f"minority n={S.n_ncc} too small for {cfg.N_FOLDS} folds")

    if problems:
        raise AssertionError(
            "COHORT MISMATCH — do not use these results:\n  - " + "\n  - ".join(problems) +
            "\n\nInspect the label column printed above. If non-ccRCC cases are showing "
            "label 1, the filenames use a token missing from NCC_TOKENS.")
    print(f"\n[OK] Cohort verified: {S.n_tot} files, {S.n_cc} ccRCC / {S.n_ncc} non-ccRCC.")

    # shared source scans + manual exclusions (after the gate, so it checks the export)
    assert cfg.DUP_POLICY in ("drop", "group"), cfg.DUP_POLICY
    _pnum = lambda s: int(re.search(r"\d+", s).group()) if re.search(r"\d+", s) else 10**9
    keep = ~np.isin(S.patient_ids, cfg.DROP_FILES)
    for h in pd.unique(image_hashes):
        idx = sorted(np.where(image_hashes == h)[0], key=lambda i: _pnum(S.patient_ids[i]))
        if len(idx) < 2:
            continue
        labs = [("ccRCC" if S.y[i] else "non-ccRCC") for i in idx]
        print(f"[DUP] shared scan {h[:12]}: " + ", ".join(f"{S.patient_ids[i]} ({l})"
                                                        for i, l in zip(idx, labs)))
        if len(set(labs)) > 1:
            print("      [!!] labels differ within one scan — resolve against pathology before publishing")
        if cfg.DUP_POLICY == "drop":
            keep[idx[1:]] = False
            print(f"      dropped: {[S.patient_ids[i] for i in idx[1:]]}")
    S.master_df = S.master_df[keep]
    S.y, image_hashes = S.y[keep], image_hashes[keep]
    S.patient_ids = [p for p, k in zip(S.patient_ids, keep) if k]
    S.GROUPS = pd.factorize(image_hashes)[0]          # one id per source scan
    S.n_cc, S.n_ncc, S.n_tot = int((S.y == 1).sum()), int((S.y == 0).sum()), len(S.y)
    print(f"[COHORT] DUP_POLICY='{cfg.DUP_POLICY}': {S.n_tot} records ({S.n_cc} ccRCC / {S.n_ncc} non-ccRCC), "
          f"{len(np.unique(S.GROUPS))} independent source scans")


@step()
def audit_shared_scans():
    """Audit shared scans."""
    _ = scan_audit(cfg.DATA_DIR)


@step()
def build_feature_matrix():
    """Build feature matrix."""
    S.X_all = S.master_df.values.astype(float)
    S.feature_names_all = S.master_df.columns.tolist()

    # Descriptive pass over the whole cohort (figures only, never fed to classifiers)
    S.full_report = {}
    _cols_full, _imp_full = select_features(S.X_all, S.y, report=S.full_report)
    _nonnan = ~np.all(np.isnan(S.X_all), axis=0)
    S.X_desc = _imp_full.transform(S.X_all[:, _nonnan])
    _order = np.arange(S.X_all.shape[1])[_nonnan]
    _pos = {c: k for k, c in enumerate(_order)}
    S.X_desc = S.X_desc[:, [_pos[c] for c in _cols_full]]
    S.names_desc = [S.feature_names_all[c] for c in _cols_full]

    print("[DESCRIPTIVE, full cohort]", json.dumps(S.full_report, indent=2))
    print("Descriptive matrix:", S.X_desc.shape)
