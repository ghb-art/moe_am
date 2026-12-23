"""Only supply the corrected generator namespace in the named worker CLI."""
import ast
import inspect
import textwrap

from .common import sha_file
from . import postcopy_profile_resume as original


def main():
    if sha_file(original.__file__) != 'bad19522bc32af27eaa695912a36ef8e0e854fbbee3779590a561c85762d3a60':
        raise RuntimeError('Original named-module resource controller changed')
    previous = original.launch
    source = textwrap.dedent(inspect.getsource(previous))
    before = 'from moe_am.postcopy_profile_bench_v2 import main; main()'
    after = 'from moe_am.postcopy_profile_namespace import worker_main; worker_main()'
    if source.count(before) != 1:
        raise RuntimeError('Named worker CLI adaptation boundary changed')
    changed = source.replace(before, after, 1)
    if ast.dump(ast.parse(changed.replace(after, before, 1)), include_attributes=False) != ast.dump(ast.parse(source), include_attributes=False):
        raise RuntimeError('Namespace recovery changed resource control')
    namespace = dict(previous.__globals__)
    exec(compile(changed, __file__+'<same-guard-worker-namespace>', 'exec'), namespace)
    original.launch = namespace['launch']
    try:
        return original.main()
    finally:
        original.launch = previous


if __name__ == '__main__':
    main()
