"""Run fixed-image contracts, then submit the bound guarded CPU stage."""
from . import local_single_projection_reference4_tests as contracts
from . import local_single_projection_reference4_config as configuration
from .common import read_json
from .local_single_pipeline import run


def main():
    contracts.main()
    config = configuration.build()
    run(read_json(config))


if __name__ == '__main__': main()
