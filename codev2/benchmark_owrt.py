# -*- coding: utf-8 -*-
"""Benchmark forward latency and memory. Use --method owrt/original/fixed/capacity."""
from run_experiment import main

if __name__ == '__main__':
    main(default_method='owrt', default_action='benchmark')
