import json
import numpy as np
import pandas as pd
import scipy.sparse as sp

CON_JSON    = '...' # JSON connectome file
CON_FOLD    = '...'
UND_CSV     = '...' # Output file name

connectome_info = json.load(open(CON_JSON))
W = sp.csr_matrix(tuple(np.load(CON_FOLD + f"weights.{p}.npy") for p in ("data", "indices", "indptr")), shape=connectome_info["weights"]["shape"])
W_coo = W.tocoo()
df = pd.DataFrame({'pre':W_coo.row,'post':W_coo.col,'syns':W_coo.data})
print(df.head())

# Convert to undirected dataframe using groupby

print('\nSorting neuron IDs')

id_matrix = df[['pre', 'post']].values

sorted_ids = np.sort(id_matrix, axis=1)

df['neuron_id_1'] = sorted_ids[:, 0]
df['neuron_id_2'] = sorted_ids[:, 1]

print('\nGrouping connections by (pre,post) pairs')

undirected_df = (
    df.groupby(['neuron_id_1', 'neuron_id_2'])['syns']
    .sum()
    .reset_index(name='undirected_syn_count')
)

print('\nSaving connectivity CSV...')
undirected_df.to_csv(UND_CSV, index=False)

print(f'\nSaved. Brain has {len(undirected_df)} connections, {undirected_df['undirected_syn_count'].sum()} synapses, and {W_coo.shape[0]} neurons.')

