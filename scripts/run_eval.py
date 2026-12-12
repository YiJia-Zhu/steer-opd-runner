#!/usr/bin/env python3
""
import argparse
import json

from rt_core.eval_runner import run_evaluation
from rt_core.core_io import read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True)
    args = parser.parse_args()
    print(json.dumps(run_evaluation(read_json(args.job)), ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
