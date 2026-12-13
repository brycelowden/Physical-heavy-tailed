import random as rnd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.ticker as ticker
import matplotlib as mpl
import time
import numpy as np
import math
from collections import Counter, defaultdict
from scipy.special import zeta
from scipy.stats import poisson
from scipy.optimize import curve_fit
import colorsys as cs
from scipy.linalg.lapack import dgttrf, dgttrs

print('Number of neurons?')
N = int(input('>'))

print('Max number of synapses?')
S = int(input('>'))

print('Synapse creation rate?')
rs = float(input('>'))

print('Number of trials?')
trials = int(input('>'))

def mean_field_probabilities(rb, rt, s_max):
    svals = list(np.arange(1,s_max + 1))
    
    alpha = (rb-rt)/rs
    gamma = 2 + 1/(rb/rt - 1)
    c = alpha**gamma/(zeta(gamma,1/alpha) - alpha**gamma)
    
    probs = [c*(1+alpha * s)**(-1 * gamma) for s in svals]

    return svals, probs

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

def run_simulation_gillespie(N, S, rb, rt, rs, trials):
    global_strength_counts = Counter()

    for k in range(trials):
        current_time = 0.0
        num_syns = 0
        
        occupants = {0: 1}
        strengths = defaultdict(int)

        while True:

            active_nodes = list(occupants.keys())
            active_counts = np.array([occupants[node] for node in active_nodes], dtype=int)
            
            node_branch_propensities = active_counts * rb
            node_trans_propensities = active_counts * rt
            node_syn_propensities = active_counts * rs
            
            total_b = node_branch_propensities.sum()
            total_t = node_trans_propensities.sum()
            total_s = node_syn_propensities.sum()
            R_total = total_b + total_t + total_s
                
            all_propensities = np.concatenate([
                node_branch_propensities, 
                node_trans_propensities, 
                node_syn_propensities
            ])
            
            r = rnd.uniform(0, R_total)
            cumulative_propensities = np.cumsum(all_propensities)
            event_idx = np.searchsorted(cumulative_propensities, r)
            
            num_nodes = len(active_nodes)
            phase_idx = event_idx // num_nodes
            node_idx = event_idx % num_nodes
            chosen_node = active_nodes[node_idx]
            
            # Branch
            if phase_idx == 0:
                occupants[chosen_node] += 1
            
            # Transition
            elif phase_idx == 1:
                occupants[chosen_node] -= 1
                
                if occupants[chosen_node] <= 0:
                    del occupants[chosen_node]
                
                target = rnd.randint(0, N - 1)
                    
                occupants[target] = occupants.get(target, 0) + 1

            # Synapse    
            elif phase_idx == 2:
                strengths[chosen_node] += 1
                num_syns += 1

                if num_syns >= S:
                    break

        global_strength_counts.update(strengths.values())
        print(f"Done with trial {k+1}/{trials} | Synapses made: {num_syns}", end='\r')

    unique_strengths = sorted(global_strength_counts.keys())
    total_elements = sum(global_strength_counts.values())
    
    probabilities = [global_strength_counts[s] / total_elements for s in unique_strengths]
    return np.array(unique_strengths), np.array(probabilities), total_elements

rb = 0.25

rts = [rb/1.1, rb/1.5, rb/2, rb/5]

all_unique_strengths=list()
all_probabilities=list()
all_total_elements=list()

all_mf_unique_strengths=list()
all_mf_probabilities=list()

all_exact_unique_strengths=list()
all_exact_probabilities=list()

for i, rt in enumerate(rts):
    newstrengths, newprobs, newtotal = run_simulation_gillespie(N, S, rb=rb, rt=rt, rs=rs, trials=trials)
    
    all_unique_strengths.append(newstrengths)
    all_probabilities.append(newprobs)
    all_total_elements.append(newtotal)

    print('Calculating mean-field probability distribution...')
    mf_strengths, mf_probabilities = mean_field_probabilities(rb = rb, rt = rt, s_max = 2000)

    all_mf_unique_strengths.append(mf_strengths)
    all_mf_probabilities.append(mf_probabilities)

    print('Calculating exact probability distribution...')
    exact_strengths, exact_probabilities = exact_connection_probabilities(rb = rb, rt=rt, s_max = 2000)

    all_exact_unique_strengths.append(exact_strengths)
    all_exact_probabilities.append(exact_probabilities)

    print(f'\nDone with simulation {i+1} which had rb = {rb} and rt = {rt}')

print('\nDone with simulations')

mm = 1 / 25.4  

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 10       
plt.rcParams['axes.titlesize'] = 10       
plt.rcParams['figure.titlesize'] = 10     
plt.rcParams['legend.fontsize'] = 9      
plt.rcParams['legend.title_fontsize'] = 9
plt.rcParams['xtick.labelsize'] = 7       
plt.rcParams['ytick.labelsize'] = 7
plt.rcParams['axes.linewidth'] = 0.5
plt.rcParams['xtick.major.width'] = 0.5
plt.rcParams['ytick.major.width'] = 0.5

fig, axs = plt.subplots(1,4,figsize=(180 * mm, 60 * mm),sharey=True, sharex = True, constrained_layout=True)

fig.supxlabel('Synapses per connection', fontsize=10)
fig.supylabel('Probability', fontsize=10)

cmap = mpl.colormaps['plasma']
colors = [cmap(0.2),cmap(0.4),cmap(0.6),cmap(0.8)]


for idx,ax in enumerate(axs):
    ax.set_xlim(1,2*10**3)
    ax.set_ylim(10**(-6),1)

    ax.scatter(all_unique_strengths[idx],all_probabilities[idx], color = colors[idx],s = 49/2,clip_on=False, zorder=10, label = 'Numeric')

    ax.plot(all_exact_unique_strengths[idx],all_exact_probabilities[idx], color = "#808080", linewidth = 2,solid_capstyle='round',clip_on=True,zorder=20,label = 'Exact')

    ax.plot(all_mf_unique_strengths[idx],all_mf_probabilities[idx], color = "#000000", linewidth = 2,solid_capstyle='round',clip_on=True,zorder=20,label = 'Mean-field')

    axs[0].legend(frameon = False, loc='upper right')

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

plt.savefig('...')

#For grid in figure S2, use the following values

#N = 139255   S = 1105   rs = 1   Trials = 1000
