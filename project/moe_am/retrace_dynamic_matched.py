"""Extra static controls at the original and the observed lookup counts."""
import csv
from pathlib import Path
import shutil
import numpy as np
from . import retrace_dynamic_quick as q
from . import retrace_dynamic_control as ctrl


def study(rows, embedding, prepare, data, gate):
    config = q.read_json(q.OUT/'config.json')
    assert q.sha_file(q.__file__)==config['source']
    assert [r['trace_sha256'] for r in rows] == config['trace_shas']
    with np.load(q.OUT/'calibration.npz') as f:
        choices = {f'fixed{k}':ctrl.fixed_count(f['hits'], k) for k in (8,16)}
    print('matched DP',choices,flush=True)
    models = {name:q.make_model(prepare,q.first_heads(plan)) for name,plan in choices.items()}
    coarse = q.coarse_deltas(data,gate,models['fixed8'])
    banks = {name:q.History(model,coarse) for name,model in models.items()}
    requests, records = [], []
    for i,row in enumerate(rows):
        raw = q.read_trace(row,embedding)
        for name in list(choices)[::(1 if i%2 else -1)]:
            result,tokens = q.run_one(banks[name],(choices[name],None,None,None),'static',row,raw)
            if i>=q.CAL:
                requests.append(dict(result,arm=name))
                records.extend(dict(t,arm=name) for t in tokens)
        if (i+1)%20 == 0:
            print('matched',i+1,flush=True)
    for name,table in [('requests',requests),('tokens',records)]:
        with (q.OUT/f'matched_{name}.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    shutil.copyfile(__file__,q.OUT/Path(__file__).name)


if __name__=='__main__':
    ctrl.study = study
    ctrl.main()
