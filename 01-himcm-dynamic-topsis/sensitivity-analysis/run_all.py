#!/usr/bin/env python3
"""Run the whole Section 9 sensitivity analysis and regenerate RESULTS_SUMMARY.md.

    cd sensitivity-analysis && python run_all.py          # ~1 min with the cached baseline
    cd sensitivity-analysis && python run_all.py --fresh  # re-run the submitted model first (~2 min more)

The submitted dynamic TOPSIS (consolidated/dynamic_topsis) is imported and run once (cache/baseline.pkl); every
experiment starts from that run. Seeds are fixed in sa/config.py, so reruns are identical.
"""
from __future__ import annotations

import sys
import time
import warnings

warnings.filterwarnings("ignore", category=ResourceWarning)


def main():
    t0 = time.time()
    import s9_0_baseline, s9_1_weights, s9_2_monte_carlo, s9_3_personas, s9_4_metrics_forecasts, s9_5_backtest
    import s9_extra_weights_heatmap, make_summary
    ctx = s9_0_baseline.main(force="--fresh" in sys.argv)
    for mod in (s9_1_weights, s9_2_monte_carlo, s9_3_personas, s9_4_metrics_forecasts, s9_5_backtest, s9_extra_weights_heatmap):
        mod.main(ctx)
    make_summary.main()
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
