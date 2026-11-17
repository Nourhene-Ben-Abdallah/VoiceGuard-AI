"""Point d'entrée des étapes issues des notebooks.

    python -m vishing_detection.pipeline.run_new_stage <etape> [--params params.yaml]

À fusionner dans run_stage.py quand tu veux un seul point d'entrée : il suffit d'y ajouter `STAGES` de new_stages.py.
"""
from __future__ import annotations

import argparse
import sys

from vishing_detection.pipeline.common import load_params
from vishing_detection.pipeline.new_stages import STAGES


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=sorted(STAGES))
    ap.add_argument("--params", default="params.yaml")
    a = ap.parse_args(argv)
    STAGES[a.stage](load_params(a.params))
    return 0


if __name__ == "__main__":
    sys.exit(main())
