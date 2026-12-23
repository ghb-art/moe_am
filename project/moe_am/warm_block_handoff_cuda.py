"""Build and load the grouped version of the existing native input copier."""

from paper80_v2.resident import _derive

from . import prefetch_direct_inputs as original


NAME = 'moe_warm_block_handoff_v1'
build = _derive(original.build, (), NAME=NAME, __file__=__file__)
load = _derive(original.load, (), NAME=NAME, __file__=__file__)
