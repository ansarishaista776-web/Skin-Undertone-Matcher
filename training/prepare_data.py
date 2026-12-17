import numpy as np
import pandas as pd

rng = np.random.default_rng(42)  # same data on every run

# ITA ranges in degrees: our own grouping into five depths
DEPTHS = {
    "Fair": (55, 75),
    "Light": (41, 55),
    "Medium": (28, 41),
    "Tan": (10, 28),
    "Deep": (-50, 10),
}

# (hue range, chroma range): ASSUMED rules for a prototype
UNDERTONES = {
    "Cool": ((35, 50), (8, 22)),
    "Neutral": ((50, 60), (8, 22)),
    "Warm": ((60, 68), (12, 26)),
    "Olive": ((68, 80), (8, 18)),
}

rows = []
for depth, ita_range in DEPTHS.items():
    for undertone, (hue_range, chroma_range) in UNDERTONES.items():
        count = 0
        while count < 100:
            ita = np.radians(rng.uniform(*ita_range))
            hue = np.radians(rng.uniform(*hue_range))
            chroma = rng.uniform(*chroma_range)

            a = chroma * np.cos(hue)
            b = chroma * np.sin(hue)
            L = 50 + b * np.tan(ita)
            if L > 92:  # unrealistically bright for skin, try again
                continue

            # Small noise, like differences between cameras
            L, a, b = np.array([L, a, b]) + rng.normal(0, 1.0, 3)

            rows.append([round(L, 2), round(a, 2), round(b, 2),
                         depth, undertone, "synthetic"])
            count += 1

columns = ["L", "a", "b", "depth", "undertone", "source"]
data = pd.DataFrame(rows, columns=columns)
data.to_csv("dataset/skin_samples.csv", index=False)

print("Rows:", len(data))
print(pd.crosstab(data["depth"], data["undertone"]))