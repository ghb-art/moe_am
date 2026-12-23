"""New compose-finite CPU proof using the sealed Direct replay unchanged.

Importing this file does not load Torch, compile, replay or launch a worker.
The full-data candidate uses the frozen240k comparison and its600-query
independent oracle. Quiet A/B compares two single-entry native implementations;
the old three-call Direct predictor is never a timed reference in this stage.
"""
from functools import partial
from pathlib import Path
from types import FunctionType
import ast
import inspect
import time

from .common import atomic_json,check_lease,read_json,sha_file
from . import cpu_direct_complete_stage as original

ROOT=Path('/opt/moe/data/results/deepseek_direct_compose_finite_cpu_v1')
EX=Path('/opt/moe/data/execution/deepseek_direct_compose_finite_cpu_v1')
BASELINE=Path('/opt/moe/data/results/deepseek_direct_complete_cpu_v1')
BASELINE_BUILD=Path('/opt/moe/data/execution/deepseek_direct_complete_cpu_v1/native')
BASELINE_FINAL='da70af52a7508208d485b7d7775cf3f0530c3a80190b523706466d7ab751845d'
ORIGINAL_STAGE_SHA='b4fd24106f0f2378c42fa0a8ac2571b33490b3315c4eabbfbe32d3532d227040'
FILES=('moe_am/cpu_direct_compose_finite.py','moe_am/cpu_direct_compose_finite.cpp',
       'moe_am/cpu_direct_compose_finite_stage.py','tests/test_cpu_direct_compose_finite.py',
       'tests/test_cpu_direct_compose_finite_torch.py','tests/test_cpu_direct_compose_finite_stage.py')
OLD_CONSTRUCTOR='old=direct.make_history(base,lead,composer=old_module,finite=finite)'
NEW_CONSTRUCTOR='old=complete.make_history(base,lead,module=old_module,finite=finite)'


def require(value,message):
    if not value:raise ValueError(message)


def _verify_original():
    require(sha_file(original.__file__)==ORIGINAL_STAGE_SHA,'Frozen original DirectComplete stage changed')


def quiet_source():
    """One constructor replacement; every timed clock and boundary is old."""
    _verify_original();before=inspect.getsource(original._quiet)
    require(before.count(OLD_CONSTRUCTOR)==1 and NEW_CONSTRUCTOR not in before,
            'Expected exactly the old quiet reference constructor')
    changed=before.replace(OLD_CONSTRUCTOR,NEW_CONSTRUCTOR,1)
    restored=changed.replace(NEW_CONSTRUCTOR,OLD_CONSTRUCTOR,1)
    require(restored==before and ast.dump(ast.parse(restored),include_attributes=False)==
            ast.dump(ast.parse(before),include_attributes=False),'Quiet changes more than its reference factory')
    return changed


def derive_quiet():
    namespace=dict(original._quiet.__globals__)
    exec(compile(quiet_source(),__file__+'<two-one-entry-quiet>','exec'),namespace)
    result=namespace['_quiet']
    require(result.__globals__ is namespace and result.__globals__ is not original._quiet.__globals__,
            'Quiet requires an isolated module-global dictionary')
    return result


def clone_run(quiet):
    """Reuse the exact frozen run/_quality/_episode without global binding."""
    _verify_original();namespace=dict(original.run.__globals__)
    namespace.update(FILES=FILES,_quiet=quiet)
    result=FunctionType(original.run.__code__,namespace,original.run.__name__,
        original.run.__defaults__,original.run.__closure__)
    result.__kwdefaults__=dict(original.run.__kwdefaults__ or {})
    require(result.__code__ is original.run.__code__ and result.__globals__ is not original.run.__globals__
        and result.__globals__['_quality'] is original._quality,
        'Full-data comparison must keep the frozen replay functions')
    return result


def baseline_module():
    """Reuse the independently sealed original one-entry binary."""
    from .cpu_direct_complete import load
    final=read_json(BASELINE/'final_complete.json');receipt=read_json(BASELINE/'release_receipt.json')
    require(sha_file(BASELINE/'final_complete.json')==BASELINE_FINAL and final['passed'] and final['CPU_only']
        and final['new_events']==240000 and final['tests']==23 and final['old_full50_replayed'] is False
        and receipt['passed'] and receipt['output_sha256']==sha_file(BASELINE/'complete.json')
        and final['files'][str(BASELINE_BUILD/'build.json')]==sha_file(BASELINE_BUILD/'build.json'),
        'Original single-entry mathematical/binary proof changed')
    module=load(BASELINE_BUILD);build=read_json(BASELINE_BUILD/'build.json')
    return module,dict(module=module.__name__,build_path=str(BASELINE_BUILD/'build.json'),
        build_sha256=sha_file(BASELINE_BUILD/'build.json'),extension_path=build['extension'],
        extension_sha256=build['extension_sha256'],final_sha256=BASELINE_FINAL,
        single_native_entry=True,history_factory='cpu_direct_complete.make_history')


def _quiet(base,records,legacy_composer,new_module,finite,lease,root,budget,request_ids,*,candidate_build):
    """The inherited legacy composer argument is deliberately not timed."""
    before=time.perf_counter_ns();old_module,old_proof=baseline_module()
    new_build=read_json(Path(candidate_build)/'build.json')
    require(new_module.__name__=='moe_cpu_direct_compose_finite_v1'
        and new_build['passed'] and new_build['cuda_initialized'] is False,
        'Quiet candidate must be the actual new compose-finite native module')
    roles=dict(reference=old_proof,candidate=dict(module=new_module.__name__,
        build_path=str(Path(candidate_build)/'build.json'),build_sha256=sha_file(Path(candidate_build)/'build.json'),
        extension_path=new_build['extension'],extension_sha256=new_build['extension_sha256'],
        single_native_entry=True,history_factory='cpu_direct_complete.make_history'),
        actual_difference='Only the BF16 composed-output finite predicate; no matching, BF16-add, routing or history change',
        one_original_history_key_gate_bank=True,requests_created_sequentially=True,
        legacy_composer_loaded_by_frozen_setup_but_not_timed_as_reference=True)
    preparation_ms=(time.perf_counter_ns()-before)/1e6
    result=derive_quiet()(base,records,old_module,new_module,finite,lease,root,budget,request_ids)
    result.update(module_roles=roles,baseline_module_load_and_identity_ms=preparation_ms,
        quiet_source_AST_reversion_verified=True,
        scope='CPU-only same-worker paired replay: original single-entry DirectComplete versus single-entry compose-finite. Not old three-call Direct or model/GPU speedup.',
        metric_interpretation='CPU-ready/Token/whole CPU predictor costs; no isolated finite-predicate microbenchmark is claimed')
    path=Path(root)/'benchmark/module_roles.json';atomic_json(path,roles);result['files'][path.name]=sha_file(path)
    (Path(root)/'README.txt').write_text('\n'.join([
        'Direct compose-finite：仅CPU验证与配对回放。',
        '新variant重新核验全部50题、3个提前距离共240000事件；旧完整预测不重跑。',
        '独立原始query-key参考仍仅2请求×4步×25层×3距离=600事件，不扩大表述。',
        '真实quiet基线是已封存单入口DirectComplete；候选是新的单入口ComposeFinite，均使用同一history factory、同一base和原key/权重。',
        'reference/direct_complete只是沿用CSV角色名；实际module和两binary SHA见benchmark/module_roles.json。',
        '原冻结stage部分setup/配置文字仍提old Direct与旧composer：这是沿用prose，旧三调用composer只由冻结setup载入，不作为本轮计时reference。',
        '原8Token预热后重置、5请求×3轮×2实现×3提前距离、CPU-ready、真实历史维护及end_request边界均保留。',
        'source0真实残差重建计入Token与wholeCPU；共享输入可用时点后的后续ID包含串行等待。',
        '报告整个预测器/Token耗时，不把整个预测器时间当有限性谓词时间；不声称GPU或端到端收益。'])+'\n')
    return result


def run(lease,*,root=ROOT,execution=EX,budget,benchmark_ids=None,module_build_dir=None,loaded_module=None):
    """Called by the separately admitted CPU2/4GiB worker only."""
    from .cpu_direct_compose_finite import load
    check_lease(lease);budget();root,execution=Path(root),Path(execution)
    build=Path(module_build_dir or execution/'native')
    module=loaded_module if loaded_module is not None else load(build)
    quiet=partial(_quiet,candidate_build=build)
    delegated=clone_run(quiet)
    return delegated(lease,root=root,execution=execution,budget=budget,benchmark_ids=benchmark_ids,
        module_build_dir=build,loaded_module=module)
