#!/usr/bin/env python3
"""Entry point for a QD run; the engine lives in ``qdexplore/engine.py``.

    python3 qd_explore.py --config configs/experiments/ns/ns_cma_nov.yaml
"""

from qdexplore.engine import main

if __name__ == "__main__":
    main()
