import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit
from scipy import odr
from scipy.special import zeta
from scipy.linalg.lapack import dgttrf, dgttrs

# First column is neuron IDs
df = pd.read_csv('...',index_col = 0) # Larva directed connectivity matrix

matrix = df.values

undirected_matrix = matrix + matrix.T

row_indices, col_indices = np.triu_indices_from(undirected_matrix, k=1)
upper_triangle_strengths = undirected_matrix[row_indices, col_indices]

active_connections = upper_triangle_strengths[upper_triangle_strengths > 0]

unique_strengths, counts = np.unique(active_connections, return_counts=True)

xdata = unique_strengths.tolist()

total_undirected_connections = counts.sum()
ydata = (counts / total_undirected_connections).tolist()

print(f'\nTotal connections: {total_undirected_connections}')

print(f'\nTotal synapses: {sum(upper_triangle_strengths)}')

def exact_connection_probabilities(rb, rt, s_max, x_max=None):

    rel_tol, margin = 1e-30, 100
    if x_max is None:
        x_max = int((abs(rb - rt) + 1) * s_max) + 200
    x = np.arange(x_max + 1, dtype=float)

    diag = rb + (rb + rt + 1) * x       # coefficient of q_{x,s}
    upper = -rt * x[1:]                 # coefficient of q_{x+1,s} in row x
    lower = -rb * x[:-1]                # coefficient of q_{x-1,s} in row x+1
    dl, d, du, du2, ipiv, info = dgttrf(lower, diag, upper)

    def solve(rhs, k):
        out, info = dgttrs(dl[:k-1], d[:k], du[:k-1], du2[:k-2], ipiv[:k], rhs[:k])
        return out

    Pi = np.empty(s_max + 1)
    q = np.zeros(x_max + 1)
    rhs = np.zeros(x_max + 1)
    rhs[1] = rb
    k = min(x_max + 1, margin + 2)
    q[:k] = solve(rhs, k)
    Pi[0] = q[:k].sum()
    for s in range(1, s_max + 1):
        last = np.flatnonzero(q[:k] > rel_tol * q[:k].max())[-1]
        if last + margin > x_max + 1:
            return exact_connection_probabilities(rb, rt, s_max, 2 * x_max)
        k_new = last + margin
        q[k_new:k] = 0.0
        k = k_new
        q[:k] = solve(x[:k] * q[:k], k)
        Pi[s] = q[:k].sum()

    s_vals = np.arange(1, s_max + 1)
    return s_vals, Pi[1:] / (1.0 - Pi[0])

X_log = np.log10(xdata)
Y_log = np.log10(ydata)

S_GRID = int(2 * np.max(xdata))
log_s_grid = np.log10(np.arange(1, S_GRID + 1))
_exact_cache = {}

def exact_log_grid(log_rb, log_rt):

    key = (log_rb, log_rt)
    if key not in _exact_cache:
        _, P = exact_connection_probabilities(10**log_rb, 10**log_rt, S_GRID)
        _exact_cache.clear()
        _exact_cache[key] = np.log10(np.maximum(P, 1e-300))
    return _exact_cache[key]

LOG_RATE_BOUNDS = (-4.0, 3.0)

def log_model_exact(p, x):

    if not all(LOG_RATE_BOUNDS[0] <= v <= LOG_RATE_BOUNDS[1] for v in p):
        return np.full_like(x, 1e10)
    return np.interp(x, log_s_grid, exact_log_grid(p[0], p[1]))

def log_model_meanfield(p, x):
    alpha, gamma = p[0], p[1]
    if alpha <= 0 or gamma <= 2:
        return np.full_like(x, 1e10)
    return np.log10(alpha**gamma) - np.log10(zeta(gamma, 1.0/alpha) - alpha**gamma) - gamma * np.log10(1.0 + alpha * (10**x))

odr_data = odr.Data(X_log, Y_log)

mf_output = odr.ODR(odr_data, odr.Model(log_model_meanfield), beta0=[1.0 / np.mean(xdata), 2.5]).run()
alpha_mf, gamma_mf = mf_output.beta
rb_guess = alpha_mf * (gamma_mf - 1)
rt_guess = alpha_mf * (gamma_mf - 2)
print(f"Mean-field fit (initial guess) -> r_b: {rb_guess:.4f}, r_t: {rt_guess:.4f}")

fit_output = odr.ODR(odr_data, odr.Model(log_model_exact),
                     beta0=[np.log10(rb_guess), np.log10(rt_guess)]).run()

rb_fit, rt_fit = 10**fit_output.beta
print(f"Exact fit -> r_b: {rb_fit:.4f}, r_t: {rt_fit:.4f}, r_b/r_t: {rb_fit/rt_fit:.4f}")
print(f"ODR stop reason: {fit_output.stopreason}")

mm = 1 / 25.4  

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial']

plt.rcParams['font.size'] = 10

plt.rcParams['axes.labelsize'] = 10      
plt.rcParams['axes.titlesize'] = 10       
plt.rcParams['figure.titlesize'] = 10  
plt.rcParams['legend.fontsize'] = 7    
plt.rcParams['legend.title_fontsize'] = 10 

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

fitx, fity = exact_connection_probabilities(rb_fit, rt_fit, 3 * 10**2)

fig, ax = plt.subplots(figsize=(60 * mm,60 * mm), constrained_layout=True)
ax.scatter(xdata,ydata, color = '#cc00a0ff',s = 49/2, zorder = 20,clip_on=False,label = 'Real')
ax.plot(fitx,fity,'k-',linewidth = 2, zorder = 30,label = 'Model (exact)',clip_on=True)
ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel('Synapses per connection')
ax.set_ylabel('Probability')
ax.set_xlim(1,3*10**2)
ax.set_ylim(0.5*10**(-5),1)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False) 

calculated_pbps = rb_fit
calculated_ptps = rt_fit
calculated_pbpt = calculated_pbps/calculated_ptps

ax.text(
    0.05, 0.05, 
    f'$r_b = ${calculated_pbps:.2f}\n$r_t = ${calculated_ptps:.2f}\n$r_b/r_t = ${calculated_pbpt:.2f}', 
    transform=ax.transAxes, 
    verticalalignment='bottom', 
    horizontalalignment='left',
    fontsize=9
)

plt.savefig('...',format = 'svg')
