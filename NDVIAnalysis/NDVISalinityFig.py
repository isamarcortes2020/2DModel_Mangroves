import glob
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

files = sorted(glob.glob('/Users/isamarcortes/Dropbox/Isamar/Papers_In_Prep/Paper_4/Data/ModelledSalinityNDVI/*.csv'))

data = []
for i in files:
    test = pd.read_csv(i)
    data.append(test)


fig, ax = plt.subplots(figsize=(9, 6), dpi=300)
'''
for i in data:
    ax.plot(
        i["x"],
        i["y_smooth"],
        color="lightgrey",
        linewidth=1.5,
        alpha=0.7,
    )
'''    
    

for file in data:
  df = pd.read_csv(file)

  # Adjust column names to match your CSV file structure:
  x = df["x"]
  y = df["y_smooth"]

  # Plot individual line in light grey
  ax.plot(x, y, color="lightgrey", linewidth=1.5, alpha=0.7)

  # Interpolate onto a common grid so we can compute an accurate overall mean trend
  y_interp = np.interp(common_x, x, y)
  all_y_vals.append(y_interp)


if all_y_vals:
  # Compute the mean across all interpolated lines
  mean_y = np.mean(all_y_vals, axis=0)

  # Optional: Smooth with a polynomial fit for a clean curve
  z = np.polyfit(common_x, mean_y, 3)
  p = np.poly1d(z)

  ax.plot(
      common_x,
      p(common_x),
      color="#d95f02",
      linewidth=3.5,
      label="Overall Trend",
  )


ax.set_title(
    "Vegetation Greenness (NDVI) Declines as Salinity Increases",
    fontsize=14,
    fontweight="bold",
    pad=15,
    color="#222222",
)
ax.set_xlabel(
    "Modeled Salinity (ppt)", fontsize=12, fontweight="bold", labelpad=10
)
ax.set_ylabel("NDVI", fontsize=12, fontweight="bold", labelpad=10)

# Set axis limits matching your visual
ax.set_xlim(60, 120)
ax.set_ylim(0.45, 0.85)

# Clean up spines
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# Legend styling
ax.legend(frameon=False, loc="upper right", fontsize=11)

plt.tight_layout()
plt.show()
