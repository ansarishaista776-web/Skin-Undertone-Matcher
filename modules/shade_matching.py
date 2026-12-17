import numpy as np
import pandas as pd
from skimage import color

SHADES_PATH = "dataset/foundation_shades.csv"
NEEDED = ["brand", "product", "product_type", "shade_name", "shade_code",
          "R", "G", "B", "hex", "L", "a", "b_lab"]


def load_shades(path=SHADES_PATH):
    try:
        shades = pd.read_csv(path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        raise ValueError(f"Shade database missing or empty: {path}")

    missing = [c for c in NEEDED if c not in shades.columns]
    if missing:
        raise ValueError(f"Shade database has missing columns: {missing}")
    return shades


def match_shades(skin_rgb, skin_lab, product_type, top=5):
    """Return the closest shades of one product type."""
    shades = load_shades()
    shades = shades[shades["product_type"] == product_type].copy()

    rgb = shades[["R", "G", "B"]].to_numpy(float)
    lab = shades[["L", "a", "b_lab"]].to_numpy(float)
    skin_rgb = np.array(skin_rgb, dtype=float)
    skin_lab = np.array(skin_lab, dtype=float)

    shades["rgb_distance"] = np.linalg.norm(rgb - skin_rgb, axis=1).round(2)
    shades["lab_distance"] = np.linalg.norm(lab - skin_lab, axis=1).round(2)
    shades["ciede2000"] = color.deltaE_ciede2000(
        np.tile(skin_lab, (len(lab), 1)), lab).round(2)

    return shades.sort_values("ciede2000").head(top)


if __name__ == "__main__":
    # Test input: the colour found in your photo
    for kind in ["Foundation", "Concealer"]:
        result = match_shades((216, 189, 175), (78.6, 7.6, 10.4), kind)
        print(f"\nTop {kind} matches")
        print(result[["shade_code", "shade_name", "hex", "rgb_distance",
                      "lab_distance", "ciede2000"]].to_string(index=False))