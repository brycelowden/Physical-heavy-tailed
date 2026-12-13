import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.colors import LogNorm, Normalize, LinearSegmentedColormap
from matplotlib.ticker import NullLocator
from matplotlib.collections import LineCollection
from scipy.stats import binned_statistic

SWEEP_CSV ='...' # Use output of 'Fig2_2dHetPlotSimulations.py'
OUTPUT_FOLD = '...'
HET_COLORMAP = 'plasma'

os.makedirs(OUTPUT_FOLD, exist_ok=True)

mm = 1 / 25.4  

FIGURE_SIZE = (58.0 * mm, 40 * mm)

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 10       
plt.rcParams['xtick.labelsize'] = 7       
plt.rcParams['ytick.labelsize'] = 7       
plt.rcParams['axes.linewidth'] = 0.5
plt.rcParams['xtick.major.width'] = 0.5
plt.rcParams['ytick.major.width'] = 0.5

plt.rcParams['mathtext.fontset'] = 'custom'
plt.rcParams['mathtext.rm'] = 'Arial'
plt.rcParams['mathtext.it'] = 'Arial:italic'
plt.rcParams['mathtext.bf'] = 'Arial:bold'
plt.rcParams['mathtext.cal'] = 'Arial'

BINS = 20
LINE_WIDTH = 3.0

print('Binning data...')

df = pd.read_csv(SWEEP_CSV)
x = (df['rb'] / df['rt']).to_numpy()
y = df['het'].to_numpy()

edges = np.logspace(np.log10(x.min()), np.log10(x.max()), BINS + 1)
centers = np.sqrt(edges[:-1] * edges[1:])

mean = binned_statistic(x, y, statistic='mean', bins=edges).statistic
std = binned_statistic(x, y, statistic='std', bins=edges).statistic
lower, upper = mean - std, mean + std

fig, ax = plt.subplots(1,1,figsize=FIGURE_SIZE, constrained_layout = True)

norm = Normalize(vmin=np.nanmin(mean), vmax=0.95)
cmap = mpl.colormaps[HET_COLORMAP]

points = np.array([centers, mean]).T.reshape(-1, 1, 2)
segments = np.concatenate([points[:-1], points[1:]], axis=1)
ax.add_collection(LineCollection(segments, colors=cmap(norm(mean[:-1])), linewidths=LINE_WIDTH,
                                 joinstyle='round', capstyle='round', zorder=3))

for i in range(BINS - 1):
    if np.isnan(mean[i]) or np.isnan(mean[i + 1]):
        continue
    ax.fill_between(centers[i:i + 2], lower[i:i + 2], upper[i:i + 2],
                    color=cmap(norm(mean[i])), alpha=0.33, edgecolor='none', zorder=2)

ax.set_xscale('log')
ax.set_xlim(centers[0], centers[-1])
ax.set_ylim(0.2,1)
ax.set_xlabel('Ratio $r_b / r_t$')
ax.set_ylabel('Heterogeneity')
ax.tick_params(which='both', direction='out', bottom=True, left=True, top=False, right=False)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

print('Saving plot...')

plt.savefig(os.path.join(OUTPUT_FOLD, 'het_vs_rbrt.svg'), format='svg')
plt.close(fig)
