"""Guarded-container entry point for the two independent CPU analyses."""
from .deepseek_layer_distance_analysis_v3 import run as timing_analysis
from .deepseek_layer_distance_load_analysis_v1 import run as load_analysis


def main():
    timing_analysis()
    load_analysis()
    print('Completed timing and paired physical-load analyses',flush=True)


if __name__=='__main__':main()
