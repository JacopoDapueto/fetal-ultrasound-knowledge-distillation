"""Random search of the hyperparameters listed under "search" in the config of a distillation.

Each trial is a run of distill.py. The best trial has the highest validation accuracy.
"""
import argparse
import itertools
import json
import os
import random
import subprocess
import sys

import yaml

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=__doc__, epilog="The other arguments are given to distill.py.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args, other_arguments = parser.parse_known_args()

    with open(args.config, encoding="utf-8") as f:
        dict_parameters = yaml.safe_load(f)

    names = list(dict_parameters["search"])
    combinations = list(itertools.product(
        *dict_parameters["search"].values()))
    random.seed(args.seed)
    combinations = random.sample(
        combinations, min(args.trials, len(combinations)))

    output_dir = os.path.join(
        args.output_dir, "search-" + dict_parameters["name_exp"])
    script = os.path.join(os.path.dirname(
        os.path.abspath(__file__)), "distill.py")

    trials = []
    for combination in combinations:
        parameters = dict(zip(names, combination))
        name = "_".join("{}{}".format(k, v) for k, v in parameters.items())

        command = [sys.executable, script, "--config", args.config, "--output-dir", output_dir,
                   "--name-exp", name, "--seed", str(args.seed)] + other_arguments
        for k, v in parameters.items():
            command += ["--" + k.replace("_", "-"), str(v)]
        subprocess.run(command, check=True)

        with open(os.path.join(output_dir, name, "results.json")) as f:
            trials.append(
                (json.load(f)["validation"]["accuracy"], parameters))

        # after each trial, so nothing is lost if the search is stopped
        trials.sort(key=lambda t: t[0], reverse=True)
        with open(os.path.join(output_dir, "trials.json"), "w") as f:
            json.dump([dict(p, validation_accuracy=a)
                      for a, p in trials], f, indent=4)

    print("Best: {:.2%}".format(trials[0][0]), trials[0][1])
