"""Expose optional ranks seven and eight without modifying the original six."""

from pathlib import Path

from paper80_v2.resident import _derive

from . import wildchat_ready_cpu as original
from .common import sha_file


NAME = 'moe_warm_block_wide_route_v1'


def translation_unit():
    original.verify_source()
    source = Path(original.__file__).with_suffix('.cpp').read_text()
    additional = Path(__file__).with_suffix('.cpp').read_text()
    for before, after in (
        ('#include <tuple>', '#include <tuple>\n#include <array>\n#include <vector>'),
        ('class ScoredRoute {', additional + '\nclass ScoredRoute {'),
        ('bool compose) const {', 'bool compose, int count) const {'),
        ('std::tuple<Tensor,Tensor,bool,Tensor> route(',
         'std::tuple<Tensor,Tensor,bool,Tensor,std::vector<int64_t>> route_wide('),
        ('finite,std::get<0>(selected).reshape({6})};',
         'finite,std::get<0>(selected).reshape({6}),remaining(probability,std::get<1>(selected),count)};'),
        ('    }\n};', '    }\n'
         '    std::tuple<Tensor,Tensor,bool,Tensor> route(const Tensor& z,const Tensor& m,const Tensor& a,bool compose) const {\n'
         '        auto [state,ids,finite,scores,extra]=route_wide(z,m,a,compose,0);\n'
         '        return {state,ids,finite,scores};\n'
         '    }\n};'),
        ('.def("route",', '.def("route_wide",&wildchat_ready_cpu::ScoredRoute::route_wide,'
         'py::call_guard<py::gil_scoped_release>())\n        .def("route",'),
    ):
        if source.count(before) != 1:
            raise ValueError(f'Original CPU route changed at {before!r}')
        source = source.replace(before, after, 1)
    return source.replace('wildchat_ready_cpu', 'warm_block_wide_route')


def identity(directory):
    source = directory / 'wide_route.cpp'
    if source.read_text() != translation_unit():
        raise ValueError('The compiled route differs from the original plus the rank extension')
    return dict(reference_sha256=original.REFERENCE_SHA256, source_sha256=sha_file(source))


def build(directory):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / 'wide_route.cpp'
    source.write_text(translation_unit(), encoding='utf8')
    compile_route = _derive(original.build, (
        ("source = Path.cwd(), Path(__file__).with_suffix('.cpp')", "source = Path.cwd(), directory/'wide_route.cpp'"),
    ), NAME=NAME, verify_source=lambda: identity(directory))
    return compile_route(directory)


def load(directory):
    directory = Path(directory).resolve()
    load_route = _derive(original.load, (), NAME=NAME, verify_source=lambda: identity(directory))
    return load_route(directory)
