"""Run the whole training pipeline in-process (used by the training container).

Locally prefer ``dvc repro`` (incremental, cached); this entrypoint exists for
environments without git/DVC metadata, e.g. ``docker run churn-train``.
"""

from __future__ import annotations

import argparse
import json

from churn.data import preprocess, validate
from churn.models import evaluate, registry, train


def main(register: bool = False, promote: bool = False) -> dict:
    summary = {"validation": validate.run()["success"]}
    summary["data"] = preprocess.run()
    summary["training"] = train.run()
    summary["evaluation"] = evaluate.run()
    if register and summary["evaluation"]["quality_gate_passed"]:
        summary["registration"] = registry.register()
        if promote:
            summary["promotion"] = registry.promote()
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--promote", action="store_true")
    args = parser.parse_args()
    print(json.dumps(main(args.register, args.promote), indent=2, default=str))
