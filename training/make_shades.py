import numpy as np
import pandas as pd
from skimage import color

# Two lightness (L) levels for each depth
DEPTHS = {
    "Fair": [82, 76], "Light": [72, 67], "Medium": [63, 58],
    "Tan": [53, 48], "Deep": [41, 33],
}

# (hue angle, chroma) for each undertone
UNDERTONES = {
    "Cool": (44, 17), "Neutral": (55, 18),
    "Warm": (64, 22), "Olive": (74, 15),
}

rows = []
for product_type, lift in [("Foundation", 0), ("Concealer", 4)]:
    for depth, levels in DEPTHS.items():
        for level, base_L in enumerate(levels, start=1):
            for undertone, (hue, chroma) in UNDERTONES.items():
                a = chroma * np.cos(np.radians(hue))
                b = chroma * np.sin(np.radians(hue))
                lab = np.array([[[base_L + lift, a, b]]])

                rgb = np.round(color.lab2rgb(lab) * 255).astype(np.uint8)
                r, g, bl = (int(v) for v in rgb[0, 0])
                L2, a2, b2 = color.rgb2lab(rgb)[0, 0]  # LAB of the final colour

                code = f"{product_type[0]}-{depth[:2].upper()}{level}-{undertone[0]}"
                rows.append({
                    "brand": "DEMO",
                    "product": f"Demo {product_type}",
                    "product_type": product_type,
                    "shade_name": f"{depth} {undertone} {level}",
                    "shade_code": code,
                    "R": r, "G": g, "B": bl,
                    "hex": f"#{r:02X}{g:02X}{bl:02X}",
                    "L": round(float(L2), 2),
                    "a": round(float(a2), 2),
                    "b_lab": round(float(b2), 2),
                    "undertone": undertone,
                    "depth": depth,
                    "reference": "Demo shade, not a real product",
                })

shades = pd.DataFrame(rows)
shades.to_csv("dataset/foundation_shades.csv", index=False)

print("Rows:", len(shades))
print(shades[["shade_code", "shade_name", "hex", "L"]].head(8))