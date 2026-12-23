"""Record and verify the active history worker's frozen source identity."""
import json
from pathlib import Path

from .common import atomic_json,digest,now,read_json,sha_file
from .local_single_pipeline import REVISION
from .rolling_budget import ROOT,budget


def run():
    names=('rolling_capture.py','rolling_history_worker.py','rolling_history_entry.py',
           'rolling_budget.py','rolling_exit.py','history_capture_v2.py',
           'deepseek_13gb_assembly_v2.py','persistent_expert_slots.py',
           'deepseek_segmented_cache_adapter.py','local_prefetch_13g_pinned.py')
    base=Path(__file__).parent;requests=ROOT/'requests.jsonl'
    common={'parity_sha256':sha_file(ROOT/'equivalence'/'complete.json'),
            'input_sha256':sha_file(requests),'revision':REVISION,
            'sources':{x:sha_file(base/x) for x in names},'seed':17,'max_new_tokens':65}
    rows=[json.loads(line) for line in requests.read_text().splitlines() if line]
    history=sorted((r for r in rows if r['dataset']=='gsm8k' and r['role']=='history'),key=lambda r:r['id'])
    identity=digest({**common,'dataset':'gsm8k','stage':'history','ids':[r['id'] for r in history]})
    seal=ROOT/'history'/'gsm8k'/'release_complete.json'
    if not seal.exists() or read_json(seal).get('identity')!=identity or read_json(seal).get('passed') is not True:
        raise ValueError('Cannot verify active history configuration against completed GSM8K stage')
    result={'passed':True,'binding':common,'verified_gsm8k_identity':identity,
            'verified_gsm8k_seal_sha256':sha_file(seal),'recorded_at':now()}
    target=ROOT/'history_run_config.json';budget(1<<20)
    if target.exists():
        previous=read_json(target)
        if any(previous.get(k)!=result[k] for k in ('binding','verified_gsm8k_identity','verified_gsm8k_seal_sha256')):
            raise ValueError('Existing history configuration differs')
        return previous
    atomic_json(target,result);return result


if __name__=='__main__':print(json.dumps(run(),ensure_ascii=False))
