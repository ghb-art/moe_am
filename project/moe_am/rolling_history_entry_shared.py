"""Run the frozen history worker using the shared GPU observation lease."""
import argparse

from .common import read_json
from .rolling_shared_observation import NoExtraProcessPoll,gpu_snapshot
from . import rolling_history_entry as entry


def run(job):
    from . import cache_transfer_probe,deepseek_13gb_lru_timing_v4
    snapshot=cache_transfer_probe.nvml_snapshot; processes=deepseek_13gb_lru_timing_v4.ProcessSamples
    cache_transfer_probe.nvml_snapshot=lambda:gpu_snapshot(job['lease_path'])
    deepseek_13gb_lru_timing_v4.ProcessSamples=NoExtraProcessPoll
    try:return entry.run(job)
    finally:
        cache_transfer_probe.nvml_snapshot=snapshot
        deepseek_13gb_lru_timing_v4.ProcessSamples=processes


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True)
    run(read_json(parser.parse_args().job))


if __name__=='__main__':main()
