"""Request-local streaming paired means and sparse supported state suffixes.

One instance owns one target layer and one evaluated request. Callers build it
from a single eligible offline slice, then append online rows only after the
whole Token commits. Values stay in the original history and are loaded by
coordinate; unsupported suffixes keep coordinates/counts rather than means.
"""
from .mechanism_core import ConditionalTable


class CausalTables:
    def __init__(self, loader, request_id, group_id, *, mechanism):
        if mechanism not in ('B1','M3','M4'):raise ValueError('Unknown mean mechanism')
        self.loader=loader;self.request_id=request_id;self.group_id=group_id;self.mechanism=mechanism
        self.baseline=ConditionalTable(loader,min_count=1,min_groups=1)
        self.conditioned=None if mechanism=='B1' else ConditionalTable(loader)
        self.coordinates=set();self.online_end=0

    def _append(self,coord,group,states):
        coord=tuple(coord);states=tuple(states)
        if len(coord)!=2 or type(coord[1]) is not int or coord[1]<1 or coord in self.coordinates:
            raise ValueError('Invalid or repeated historical endpoint')
        if not isinstance(group,str) or not group:raise ValueError('Missing document group')
        # Invalid values must be filtered before changing counts or sums.
        self.baseline._check_pair(*self.loader(coord))
        self.baseline.add(('*',),coord,group)
        if self.conditioned is not None:
            maximum=1 if self.mechanism=='M3' else min(4,len(states))
            for k in range(1,maximum+1):
                suffix=states[-k:]
                if any(s is None for s in suffix):continue
                self.conditioned.add(suffix,coord,group)
        self.coordinates.add(coord)

    def add_offline(self,coord,group,states=()):
        if coord[0]==self.request_id or group==self.group_id:
            raise ValueError('Current request or document group leaked into offline history')
        self._append(coord,group,states)

    def commit(self,coord,group,states=(),*,publication,eligible=True):
        """Commit a completed online row; step zero is not an endpoint."""
        rid,step=coord
        if rid!=self.request_id or group!=self.group_id or type(step) is not int or step!=self.online_end:
            raise ValueError('Online commit is out of order or crosses requests')
        if publication.step is not None or publication.next_step!=step+1:
            raise ValueError('Only a fully published Token may update historical tables')
        if not isinstance(eligible,bool):raise ValueError('Eligibility must be explicit')
        if step>=1 and eligible:self._append(coord,group,states)
        self.online_end+=1

    def predict(self,states=()):
        states=tuple(states)
        if self.conditioned is not None and states:
            if self.mechanism=='M3':
                pair,meta=self.conditioned.lookup(states[-1:]);meta={'suffix_length':1,**meta}
            else:pair,meta=self.conditioned.longest(states)
            if pair is not None:return pair,{'fallback':None,**meta}
        pair,meta=self.baseline.lookup(('*',))
        if pair is not None:return pair,{'fallback':None if self.mechanism=='B1' else 'B1','suffix_length':0,**meta}
        return None,{'fallback':'B0','suffix_length':0,'count':0,'groups':0,'supported':False}
