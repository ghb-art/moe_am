"""Replaceable mechanism dispatch over a causal backend.

The backend owns legal history, GPU query projection and original M1; the
dispatcher never sees the target Token's unrevealed outputs. All methods
return a continuous (m,a) pair for a single common router.
"""
METHODS=('B0','B1','M1','M2H2','M2H4','M3','M4')


def predict(method,backend,*,diagnostic_permutation=None):
    """Produce pair and metadata. Empty mean history falls back to B0."""
    if method not in METHODS:raise ValueError('Unknown mechanism')
    if diagnostic_permutation is not None and method!='M2H4':
        raise ValueError('Only M2H4 has an ordering diagnostic')
    if method=='B0':return backend.zero_pair(),{'fallback':None}
    if method=='B1':
        pair,meta=backend.mean()
        return (pair,meta) if pair is not None else (backend.zero_pair(),{**meta,'fallback':'B0'})
    if method=='M1':
        pair,meta=backend.m1()
        return (pair,meta) if pair is not None else (backend.zero_pair(),{**meta,'fallback':'B0'})
    if method in ('M2H2','M2H4'):
        size=2 if method=='M2H2' else 4
        coord,meta=backend.window(size,permutation=diagnostic_permutation)
        if coord is not None:
            pair=backend.value(coord)
            return pair,{**meta,'candidate':coord,'fallback':None}
        pair,base=backend.m1()
        return ((pair,{**meta,'m1':base,'fallback':'M1'}) if pair is not None else
                (backend.zero_pair(),{**meta,'m1':base,'fallback':'M1_B0'}))
    state=backend.state()
    pair,meta=backend.conditional(method,state)
    if pair is not None:return pair,{**meta,'fallback':None}
    pair,base=backend.mean()
    if pair is not None:return pair,{**meta,'baseline':base,'fallback':'B1'}
    return backend.zero_pair(),{**meta,'baseline':base,'fallback':'B0'}
