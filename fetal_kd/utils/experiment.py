import json
import os
import random

import numpy as np
import tensorflow as tf
import yaml

from fetal_kd.data import Dataset
from fetal_kd.utils.metrics import balanced_accuracy, compute_confusion, plot_confusion


# arguments used by all the scripts; an argument that is not given keeps the value of the config
def add_common_arguments(parser):
    parser.add_argument("--config", required=True,
                        help="yaml file of the experiment, see configs/")
    parser.add_argument("--dataset-folder", default="Dataset",
                        help="folder with the csv file and the folder Images")
    parser.add_argument("--csv-name", default="FETAL_PLANES_DB_data.csv")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--name-exp", help="name of the experiment")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--seed", type=int, default=42)


# parameters of the config, updated with the arguments of the command line
def load_parameters(args):

    with open(args.config, encoding="utf-8") as f:
        dict_parameters = yaml.safe_load(f)

    dict_parameters.update(
        {k: v for k, v in vars(args).items() if v is not None})

    print("Parameters: ", dict_parameters)
    return dict_parameters


def start_experiment(args):

    # do not take all the memory of the gpu
    for gpu in tf.config.list_physical_devices('GPU'):
        tf.config.experimental.set_memory_growth(gpu, True)

    tf.random.set_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    return load_parameters(args)


def get_experiment_folder(dict_parameters):
    folder = os.path.join(
        dict_parameters["output_dir"], dict_parameters["name_exp"])
    os.makedirs(folder, exist_ok=True)
    return folder


def load_dataset(dict_parameters, class_idx=None):

    dataset = Dataset(dict_parameters)

    print("LOADING DATA START")
    dataset.load_data(class_idx=class_idx)
    print("LOADING DATA END")

    return dataset


def get_input_tensor(dict_parameters):
    return tf.keras.layers.Input(shape=(
        dict_parameters["IMG_SIZE"], dict_parameters["IMG_SIZE"], 3), batch_size=dict_parameters["batch_size"])


# writer for tensorboard, with some examples of the images
def create_file_writer(folder, dataset):

    file_writer = tf.summary.create_file_writer(folder)
    with file_writer.as_default():
        for x, y in dataset.train:
            tf.summary.image("Training examples", x, max_outputs=16, step=0)
            break

        for x, y in dataset.validation:
            tf.summary.image("Validation examples", x, max_outputs=16, step=0)
            break

    return file_writer


# confusion matrix and accuracy, saved in the folder of the experiment
def evaluate_model(model, dataset, dict_parameters, folder, sets=("validation", "test")):

    results = {}
    for name in sets:
        matrix, accuracy = compute_confusion(
            getattr(dataset, name), dataset, model, dict_parameters)
        mean_acc, std_acc = balanced_accuracy(matrix)

        plot_confusion(matrix, dataset.label_list, name + " set",
                       os.path.join(folder, "confusion-{}.png".format(name)))

        results[name] = {"accuracy": accuracy, "balanced_accuracy": mean_acc,
                         "std": std_acc, "confusion_matrix": matrix.tolist()}
        print("{} set: accuracy {:.2%} - balanced accuracy {:.2%} - std {:.2%}".format(
            name, accuracy, mean_acc, std_acc))

    with open(os.path.join(folder, "results.json"), "w") as f:
        json.dump(results, f, indent=4)

    return results
