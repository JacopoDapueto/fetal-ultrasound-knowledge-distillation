"""Accuracy, balanced accuracy and confusion matrix of a trained network."""
import argparse

import _path

from fetal_kd.models import get_model
from fetal_kd.utils.experiment import (add_common_arguments, evaluate_model, get_experiment_folder,
                                       get_input_tensor, load_dataset, start_experiment)

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--sets", nargs="+", default=["validation", "test"],
                        choices=["validation", "test"])
    dict_parameters = start_experiment(parser.parse_args())

    folder = get_experiment_folder(dict_parameters)
    dataset = load_dataset(dict_parameters)

    # the configs of the distillation have no architecture: the network is the student
    model = get_model(dict_parameters.get("architecture", "sononet"), dict_parameters,
                      get_input_tensor(dict_parameters), exclude_last=False)
    model.load_weights(dict_parameters["weights"])

    evaluate_model(model, dataset, dict_parameters,
                   folder, dict_parameters["sets"])
