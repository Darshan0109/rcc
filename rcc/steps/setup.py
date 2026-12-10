"""Seeds, output folder, library versions and plot style."""
import json
import os
import random
import sys
import warnings
from pathlib import Path

import imblearn
import matplotlib.pyplot as plt
import numpy as np
import sklearn

from rcc import config as cfg
from rcc.state import S
from rcc.steps._runner import step


@step()
def setup():
    """Fix the seeds, create the output folder and record the library versions."""
    os.environ["PYTHONHASHSEED"] = "0"; random.seed(cfg.SEED); np.random.seed(cfg.SEED)
    warnings.filterwarnings("ignore")

    S.OUT = Path(cfg.OUTPUT_DIR); S.OUT.mkdir(exist_ok=True)

    versions = {"python": sys.version.split()[0], "scikit-learn": sklearn.__version__,
                "imbalanced-learn": imblearn.__version__}
    if cfg.HAS_XGB: import xgboost; versions["xgboost"] = xgboost.__version__
    if cfg.HAS_LGB: import lightgbm; versions["lightgbm"] = lightgbm.__version__
    (S.OUT / "versions.json").write_text(json.dumps(versions, indent=2))
    print("[VERSIONS]", versions)

    plt.rcParams.update({"font.family": "serif", "font.size": 11,
                         "axes.titlesize": 13, "axes.labelsize": 12,
                         "legend.fontsize": 9, "figure.dpi": 150,
                         "savefig.dpi": 300, "savefig.bbox": "tight",
                         "axes.spines.top": False, "axes.spines.right": False})
    print(f"Config loaded. threshold={cfg.THRESHOLD} | {cfg.N_FOLDS}-fold x {cfg.N_REPEATS} repeats"
          f" | reference by {cfg.REF_BY} AUC")
