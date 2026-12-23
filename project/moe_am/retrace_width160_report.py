"""Paired WildChat-160 summaries using the frozen width sweep's estimators."""

from paper80_v2.resident import _derive
from . import retrace_width_report as original


# Keep the per-request denominators, EOS handling, seeds and stratified samples
# identical to the first sweep. H=1 is outside this sweep, so use H=2 and H=3.
_bases = (('for base in (1, 3)', 'for base in (2, 3)'),)
_model = _derive(original._model, _bases)
_csv = _derive(original._csv, _bases)
_section = _derive(original._section, (("for base in ('1', '3')", "for base in ('2', '3')"),))
_write = _derive(original.report, (
    ('!= 80 or sorted', '!= 160 or sorted'),
    ('!= [10] * 8', '!= [20] * 8'),
    ('same 80 ordered requests, ten per category', 'same 160 ordered requests, twenty per category'),
    ('WildChat 80 题一轮，八类各 10 题', 'WildChat 160 题一轮，八类各 20 题'),
    ('每组检索一次，H=1 为逐层预测。', '每组检索一次，H 取 2、3、4、5、6。'),
    ('每个模型只跑一轮，最低均值仅用于筛选，不自动更改默认配置，也不用于跨模型比较速度。',
     '每个模型的每个配置仅运行一轮。增加题数不能排除不同时段的系统负载波动。'
     '最低均值仅用于筛选，不能据此确定该组长在重复运行中仍然最快。'),
), _model=_model, _csv=_csv, _section=_section)


def report(root, results, widths):
    """Refresh reports from complete arms while allowing other widths to be pending."""
    if not widths or any(sorted(hs) != [2, 3, 4, 5, 6] for hs in widths.values()):
        raise ValueError('Expected widths 2 to 6 for the WildChat-160 sweep')
    return _write(root, results, widths)
