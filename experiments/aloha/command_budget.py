"""Compare two ways of spending three forecast + three value calls per candidate.

All ordered triples of three distinct shared donors versus taking the same
shared donor three times. Marginals for each of the three paths are equal.
For each path use just its first clean estimate and its first value draw.
The forecasts have three different initial noises and share the value noise.
Enumeration is an expectation over planner configurations, not a sample size.
"""
from itertools import permutations
import numpy as np
from command_stats import aggregate,metric,compare

TRIPLES=np.array(list(permutations(range(8),3)))

def compute(x,d):
    v=x['matrix_values'][:,:,:,1,:,0].astype(float) # repeats x command x donor x path
    same=aggregate(v).transpose(0,2,1)
    mixed=aggregate(np.stack([v[:,:,TRIPLES[:,k],k] for k in range(3)],axis=-1)).transpose(0,2,1)
    plain=v.transpose(0,2,1,3)
    assert np.allclose(np.stack([v[:,:,TRIPLES[:,k],k].mean(-1) for k in range(3)],-1),plain.mean(1))
    for label in ('raw','donor'):
        target=x['reference_'+label].astype(float).mean(0)
        root='budget/'+label+'/'
        for name,z in [('same',same),('mixed',mixed)]:
            metric(d,root+name,z,target)
        for bg in ('raw','canonical','mean'):
            z=x['values_'+bg]
            metric(d,root+bg,aggregate(z[:,:,1,:,0]),target)
            metric(d,root+bg+'_deep',aggregate(z[:,:,0,2,:1]),target)
            metric(d,root+bg+'_value',aggregate(z[:,:,1,2,4:]),target)
        for ctrl in ('same','raw','canonical','mean','raw_deep','raw_value'):
            compare(d,root+'mixed_minus_'+ctrl,root+'mixed',root+ctrl)
