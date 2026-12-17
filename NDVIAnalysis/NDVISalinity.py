#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Sep 26 13:47:34 2026

@author: isamarcortes
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu May 28 17:43:42 2026

@author: isamarcortes
"""

import pandas as pd
import glob
import numpy as np
import matplotlib.pyplot as plt 

# 1. Load data
files = sorted(glob.glob('/Users/isamarcortes/Dropbox/Isamar/Papers_In_Prep/Paper_4/Data/ModelledSalinityNDVI/*.csv'))

all_data = []
for file in files:
    df = pd.read_csv(file)
    all_data.append(df)

# Setup the plot style for a cleaner look
plt.figure(figsize=(8, 5.5), dpi=150)
ax = plt.gca()

# 2. Plot individual lines in a muted, soft gray
for df in all_data:
    plt.plot(df['x'], df['y_smooth'], color='lightgray', alpha=0.7, linewidth=1.5, label='_nolegend_')

# 3. Calculate and plot the overall trend (Mean/Ensemble)
# We concatenate all data to fit a collective trend line
combined_df = pd.concat(all_data)

# Option A: A polynomial trend line (degree 2 captures the gentle curve well)
poly_coeffs = np.polyfit(combined_df['x'], combined_df['y_smooth'], deg=2)
poly_func = np.poly1d(poly_coeffs)

# Generate smooth x-values for the trend line across your range
x_trend = np.linspace(60, 120, 100)
y_trend = poly_func(x_trend)

# Plot the dominant trend line
plt.plot(x_trend, y_trend, color='#d95f02', linewidth=3.5, label='Overall Trend')

# 4. Clean up axes and text
plt.xlabel('Modeled Salinity (ppt)', fontsize=12, fontweight='bold', labelpad=10)
plt.ylabel('NDVI', fontsize=12, fontweight='bold', labelpad=10)
plt.xlim(60, 120)
plt.ylim(0.45, 0.85)

# Style tweaks: remove top/right spines for a modern look
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.tick_params(axis='both', which='major', labelsize=11)

# Add a clean legend and a descriptive title
plt.legend(frameon=False, loc='upper right', fontsize=11)
plt.title('Vegetation Greenness (NDVI) Declines as Salinity Increases', 
          fontsize=14, fontweight='bold', pad=15, loc='left', color='#333333')

plt.tight_layout()
plt.show()
