"""
List the fake TNBC "cell" in mibitof_coords/coords.pickle: Keren's label images use label 1 for the background
(up to 72 % of the image, split into many patches; cellData.csv starts at label 2), but get_mibitof() only
treated label 0 as background, so each TNBC image got one node at the background's centre of mass.
Writes mibitof_coords/tnbc_background_nodes.csv (dataset, row, col, as int16 like get_mibitof);
compute_fits.load_datasets() drops these rows. The pickle itself stays unchanged.

    cd truncated_graphs/ && pixi run python src/computational_effects/tnbc_background_nodes.py
"""
import pickle

import numpy as np
import pandas as pd
import tifffile
from compute_fits import COORDS_PICKLE, ROOT
from scipy.ndimage import center_of_mass

DATA = ROOT / "data" / "keren_tnbc"
OUT = ROOT / "mibitof_coords" / "tnbc_background_nodes.csv"

if __name__ == "__main__":
    with open(COORDS_PICKLE, "rb") as f:
        coords = pickle.load(f)
    rows = []
    for key in sorted(k for k in coords if k.startswith("TNBC_mibitof:")):
        im = tifffile.imread(DATA / key.split(":", 1)[1])
        com = np.array(center_of_mass(im == 1)).astype(np.int16)
        hits = np.flatnonzero((np.asarray(coords[key]) == com).all(axis=1))
        assert len(hits) == 1, (key, com, hits)
        rows.append({"dataset": key, "row": int(com[0]), "col": int(com[1])})
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"wrote {OUT} ({len(rows)} images)")
