"""Re-extract one cohort for the cortex-normalization and isotropic-resampling analyses.

Called by `rcc.steps.sensitivity.comparator_and_reextraction` as
    python extract_m45_features.py COHORT OUT_DIR ISO_MM WORK KITS_CSV KITS_KIDNEY MPUH_MANIFEST TUMOUR_LABEL
COHORT is "KiTS23" or "MPUH". Writes one row per case to OUT_DIR/<COHORT>_m45.csv: the 102
PyRadiomics features at ISO_MM isotropic spacing, the renal parenchyma attenuation of the kidney
away from the tumor (cortex_hu) and the aortic attenuation (aorta_hu). Resumes where it stopped.
"""
import sys
COHORT, OUT_DIR, ISO_MM, WORK, KITS_CSV, KITS_KIDNEY, MPUH_MANIFEST, MPUH_TUMOUR_LABEL = (
    sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6], sys.argv[7], int(sys.argv[8]))
IMAGE_URL = "https://huggingface.co/datasets/neheller/KiTS-Challenge-Imaging/resolve/main/images/{case}.nii.gz"
KITS23_REPO = WORK + "/kits23"
import os, json, time, pathlib, subprocess, shutil, urllib.request, logging
import numpy as np, pandas as pd, SimpleITK as sitk
from scipy import ndimage
from radiomics import featureextractor
logging.getLogger("radiomics").setLevel(logging.ERROR)
os.makedirs(OUT_DIR, exist_ok=True); os.makedirs(WORK, exist_ok=True)
OUT_CSV = pathlib.Path(OUT_DIR) / f"{COHORT}_m45.csv"

FEATURES = {"shape": ["Elongation", "Flatness", "LeastAxisLength", "MajorAxisLength", "Maximum2DDiameterColumn", "Maximum2DDiameterRow", "Maximum2DDiameterSlice", "Maximum3DDiameter", "MeshVolume", "MinorAxisLength", "Sphericity", "SurfaceArea", "SurfaceVolumeRatio", "VoxelVolume"], "firstorder": ["10Percentile", "90Percentile", "Energy", "Entropy", "InterquartileRange", "Kurtosis", "Maximum", "MeanAbsoluteDeviation", "Mean", "Median", "Minimum", "Range", "RobustMeanAbsoluteDeviation", "RootMeanSquared", "Skewness", "TotalEnergy", "Uniformity", "Variance"], "glcm": ["Autocorrelation", "ClusterProminence", "ClusterShade", "ClusterTendency", "Contrast", "Correlation", "DifferenceAverage", "DifferenceEntropy", "DifferenceVariance", "Id", "Idm", "Idmn", "Idn", "Imc1", "Imc2", "InverseVariance", "JointAverage", "JointEnergy", "JointEntropy", "MCC", "MaximumProbability", "SumAverage", "SumEntropy", "SumSquares"], "gldm": ["DependenceEntropy", "DependenceNonUniformity", "DependenceNonUniformityNormalized", "DependenceVariance", "GrayLevelNonUniformity", "GrayLevelVariance", "HighGrayLevelEmphasis", "LargeDependenceEmphasis", "LargeDependenceHighGrayLevelEmphasis", "LargeDependenceLowGrayLevelEmphasis", "LowGrayLevelEmphasis", "SmallDependenceEmphasis", "SmallDependenceHighGrayLevelEmphasis", "SmallDependenceLowGrayLevelEmphasis"], "glrlm": ["GrayLevelNonUniformity", "GrayLevelNonUniformityNormalized", "GrayLevelVariance", "HighGrayLevelRunEmphasis", "LongRunEmphasis", "LongRunHighGrayLevelEmphasis", "LongRunLowGrayLevelEmphasis", "LowGrayLevelRunEmphasis", "RunEntropy", "RunLengthNonUniformity", "RunLengthNonUniformityNormalized", "RunPercentage", "RunVariance", "ShortRunEmphasis", "ShortRunHighGrayLevelEmphasis", "ShortRunLowGrayLevelEmphasis"], "glszm": ["GrayLevelNonUniformity", "GrayLevelNonUniformityNormalized", "GrayLevelVariance", "HighGrayLevelZoneEmphasis", "LargeAreaEmphasis", "LargeAreaHighGrayLevelEmphasis", "LargeAreaLowGrayLevelEmphasis", "LowGrayLevelZoneEmphasis", "SizeZoneNonUniformity", "SizeZoneNonUniformityNormalized", "SmallAreaEmphasis", "SmallAreaHighGrayLevelEmphasis", "SmallAreaLowGrayLevelEmphasis", "ZoneEntropy", "ZonePercentage", "ZoneVariance"]}
# Same settings as the original extraction except resampledPixelSpacing
SETTINGS = {"minimumROIDimensions": 2, "minimumROISize": None, "normalize": False,
            "normalizeScale": 1, "removeOutliers": None, "resampledPixelSpacing": [ISO_MM] * 3,
            "interpolator": "sitkBSpline", "preCrop": False, "padDistance": 5,
            "distances": [1], "force2D": False, "force2Ddimension": 0,
            "resegmentRange": None, "label": 1, "additionalInfo": True,
            "binWidth": 25.0, "symmetricalGLCM": True, "correctMask": True}
assert sum(len(v) for v in FEATURES.values()) == 102
EXT = featureextractor.RadiomicsFeatureExtractor(**SETTINGS)
EXT.disableAllImageTypes(); EXT.enableImageTypeByName("Original")
EXT.disableAllFeatures(); EXT.enableFeaturesByName(**FEATURES)

def read_image(path):
    p = pathlib.Path(path)
    if p.is_dir():                                      # DICOM series
        r = sitk.ImageSeriesReader(); r.SetFileNames(r.GetGDCMSeriesFileNames(str(p)))
        return r.Execute()
    im = sitk.ReadImage(str(p))
    if im.GetNumberOfComponentsPerPixel() > 1:          # Slicer .seg.nrrd with several layers
        im = sitk.VectorIndexSelectionCast(im, 0)
    return im

def on_image_grid(mask, img):
    """Bring a mask onto the CT grid (nearest neighbour) if Slicer exported it cropped."""
    if (mask.GetSize() == img.GetSize() and np.allclose(mask.GetSpacing(), img.GetSpacing())
            and np.allclose(mask.GetOrigin(), img.GetOrigin(), atol=1e-3)):
        mask.CopyInformation(img); return mask
    return sitk.Resample(mask, img, sitk.Transform(), sitk.sitkNearestNeighbor, 0, mask.GetPixelID())

def iso_features(img, tumour):
    res = EXT.execute(img, tumour, label=1)
    return {k: float(np.real(v)) for k, v in res.items() if k.startswith("original_")}

def reference_hu(a, kidney, aorta, tumour, sp):
    """cortex_hu: 90th percentile of the kidney farthest from the tumour, tumour (+5 mm)
    removed and the edge eroded, so it reads the enhancing parenchyma.
    aorta_hu: median of the eroded aorta."""
    out = {"cortex_hu": np.nan, "kidney_p50": np.nan, "aorta_hu": np.nan, "kidney_voxels": 0}
    tum = tumour > 0
    if tum.any() and kidney is not None and kidney.any():
        near = ndimage.binary_dilation(tum, iterations=max(1, int(round(5 / sp.min()))))
        lab, n = ndimage.label(kidney & ~near)
        if n:
            sizes = ndimage.sum(lab > 0, lab, range(1, n + 1))
            comps = [i + 1 for i in np.argsort(sizes)[::-1][:2] if sizes[i] > 500]
            if comps:
                tc = np.array(ndimage.center_of_mass(tum)) * sp
                far = max(comps, key=lambda c: np.linalg.norm(np.array(ndimage.center_of_mass(lab == c)) * sp - tc))
                k = ndimage.binary_erosion(lab == far, iterations=1)
                v = a[k]; v = v[(v > -50) & (v < 500)]
                if len(v) >= 200:
                    out |= {"cortex_hu": float(np.percentile(v, 90)), "kidney_p50": float(np.percentile(v, 50)),
                            "kidney_voxels": int(len(v)), "contralateral": int(len(comps) > 1)}
    if aorta is not None:
        m = ndimage.binary_erosion(aorta)
        if m.sum() >= 20:
            out["aorta_hu"] = float(np.median(a[m]))
    return out

def totalseg(img):
    """Kidneys and aorta from TotalSegmentator, returned on the CT grid as numpy masks."""
    src = pathlib.Path(WORK) / "ts_in.nii.gz"; dst = pathlib.Path(WORK) / "ts_out"
    sitk.WriteImage(img, str(src)); shutil.rmtree(dst, ignore_errors=True)
    subprocess.run(["TotalSegmentator", "-i", str(src), "-o", str(dst), "--roi_subset",
                    "kidney_left", "kidney_right", "aorta", "--quiet"], check=True)
    get = lambda n: sitk.GetArrayFromImage(on_image_grid(sitk.ReadImage(str(dst / f"{n}.nii.gz")), img)) > 0
    return get("kidney_left") | get("kidney_right"), get("aorta")

def one_case(case_id, img, tumour_mask, kidney=None, aorta=None):
    tumour_mask = sitk.Cast(tumour_mask > 0, sitk.sitkUInt8)
    row = {"case_id": case_id, "spacing": "x".join(f"{s:.2f}" for s in img.GetSpacing())}
    row |= iso_features(img, tumour_mask)
    a = sitk.GetArrayFromImage(img).astype(np.float32)
    sp = np.array(img.GetSpacing())[::-1]
    if kidney is None:
        kidney, aorta2 = totalseg(img); aorta = aorta if aorta is not None else aorta2
        row["kidney_source"] = "TotalSegmentator"
    else:
        row["kidney_source"] = "reference label"
    row |= reference_hu(a, kidney, aorta, sitk.GetArrayFromImage(tumour_mask), sp)
    return row

if COHORT == "KiTS23":
    if not os.path.exists(KITS23_REPO):
        subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/neheller/kits23", KITS23_REPO], check=True)
    cases = pd.read_csv(KITS_CSV)["case_id"].astype(str).tolist()
    jobs = [(c, None, None) for c in cases]
else:
    man = pd.read_csv(MPUH_MANIFEST)
    assert {"file", "image", "mask"} <= set(man.columns), "manifest needs columns file, image, mask"
    jobs = list(man[["file", "image", "mask"]].itertuples(index=False, name=None))
done = set(pd.read_csv(OUT_CSV).case_id.astype(str)) if OUT_CSV.exists() else set()
jobs = [j for j in jobs if str(j[0]) not in done]
print(f"{COHORT}: {len(done)} done, {len(jobs)} to go")

for i, (case, img_path, mask_path) in enumerate(jobs, 1):
    t0 = time.time()
    try:
        if COHORT == "KiTS23":
            dst = pathlib.Path(WORK) / f"{case}.nii.gz"
            if not dst.exists():
                urllib.request.urlretrieve(IMAGE_URL.format(case=case), dst)
            img = sitk.ReadImage(str(dst))
            seg = on_image_grid(sitk.ReadImage(f"{KITS23_REPO}/dataset/{case}/segmentation.nii.gz"), img)
            s = sitk.GetArrayFromImage(seg)
            if KITS_KIDNEY == "label":
                row = one_case(case, img, seg == 2, kidney=(s == 1), aorta=None)   # 1 kidney, 2 tumour
            else:
                row = one_case(case, img, seg == 2)
            dst.unlink(missing_ok=True)
        else:
            img = read_image(img_path)
            msk = on_image_grid(read_image(mask_path), img)
            row = one_case(case, img, msk == MPUH_TUMOUR_LABEL)
        pd.DataFrame([row]).to_csv(OUT_CSV, mode="a", header=not OUT_CSV.exists(), index=False)
        print(f"[{i}/{len(jobs)}] {case}: cortex {row['cortex_hu']:.0f} HU, aorta {row['aorta_hu']:.0f} HU, "
              f"tumour mean {row['original_firstorder_Mean']:.0f} HU ({time.time() - t0:.0f} s)")
    except Exception as e:
        print(f"[{i}/{len(jobs)}] {case} FAILED: {e}")

d = pd.read_csv(OUT_CSV)
print(len(d), "rows;", d.cortex_hu.isna().sum(), "without cortex;", d.aorta_hu.isna().sum(), "without aorta")
print(d[["cortex_hu", "aorta_hu", "original_firstorder_Mean"]].describe().round(1))
