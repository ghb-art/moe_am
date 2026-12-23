"""Paired WildChat full-window diagnostics with cross-token GPU residency."""
from pathlib import Path
from paper80_v2.resident import _derive
from . import retrace_group_parameters as original
from .common import read_json, sha_file
from .deepseek_grouped_13g import rebind

ENTRY = 'moe_am.retrace_cached_windows'
UNIT = 'moe-retrace-cached-windows-20261218-v1'
ROOT = original.ROOT.with_name('deepseek_wildchat_cached_windows_v1')
EXECUTION = original.EXECUTION.with_name(ROOT.name)
ARMS = ('probe/h3', 'probe/h5')
launch = rebind(original.launch, ENTRY=ENTRY, UNIT=UNIT)
budget = rebind(original.budget, ROOT=ROOT, EXECUTION=EXECUTION)
progress = rebind(original.progress, ROOT=ROOT)
accepted = rebind(original.accepted, ROOT=ROOT)
stage = rebind(original.stage, ROOT=ROOT, EXECUTION=EXECUTION, ENTRY=ENTRY, budget=budget, progress=progress)
wait_for_space = rebind(original.wait_for_space, ROOT=ROOT, budget=budget)
run_arm = rebind(original.run_arm, stage=stage, EXECUTION=EXECUTION, wait_for_space=wait_for_space)

def plan():
    cold = original.plan()
    if cold != read_json(original.ROOT/'schedule.json'):
        raise ValueError('Input, code or source experiment changed')
    cold['sources'][Path(__file__).name] = sha_file(Path(__file__))
    cold.update(arms=list(ARMS), weights='cross-token reuse', shadow=None)
    return cold

def configuration(name, schedule):
    new = original.configuration(name, schedule)
    new['token_local_weights'] = False
    old = read_json(original.ROOT/name/'config.json')
    if {k for k in new.keys() | old.keys() if new.get(k)!=old.get(k)} != {
            'token_local_weights','queue_sources','span_binding'}:
        raise ValueError('Expected only the cache reuse contrast')
    return new

# A resident expert needs no H2D and a wait can refer to an earlier step or
# an untracked prefill copy. Mirror _charge_wait in the original trace probes.
summarize = _derive(original.summarize, (
    ("""    if used != steps*26*6:
        raise ValueError('Missing Token-local transfers')""",
     """    if cfg['token_local_weights'] or used > steps*26*6:
        raise ValueError('Unexpected weight reuse configuration or copy count')"""),
    ("""        if index<0 or trace['copies'][int(index)][:3]!=[t,l,e]:
            raise ValueError('Wait does not refer to a current Token copy')""",
     """        if index < 0:
            continue
        owner = trace['copies'][int(index)]
        if owner[0] > t or owner[1:3] != [l,e]:
            raise ValueError('Wait does not refer to a live expert copy')"""),
))

class Requests(original.Requests):
    __init__ = rebind(original.Requests.__init__, ROOT=ROOT)
    progress = rebind(original.Requests.progress, progress=progress)
    verify_smoke = rebind(original.Requests.verify_smoke, ARMS=ARMS, accepted=accepted)
    save = rebind(original.Requests.save, ROOT=ROOT, summarize=summarize)

deep_engine = rebind(original.deep_engine, budget=budget)
execute = rebind(original.execute, ENTRY=ENTRY, ROOT=ROOT, EXECUTION=EXECUTION,
                 Requests=Requests, deep_engine=deep_engine)
run = rebind(original.run, ROOT=ROOT, EXECUTION=EXECUTION, ARMS=ARMS, accepted=accepted,
             plan=plan, configuration=configuration, wait_for_space=wait_for_space,
             run_arm=run_arm, budget=budget, progress=progress)
status = rebind(original.status, ROOT=ROOT)
main = rebind(original.main, ENTRY=ENTRY, launch=launch, execute=execute, run=run, ROOT=ROOT,
              progress=progress, status=status)
if __name__=='__main__':
    main()
