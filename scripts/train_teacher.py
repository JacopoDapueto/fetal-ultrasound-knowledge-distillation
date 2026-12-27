"""Fine-tune DenseNet169 or MobileNet from the ImageNet weights."""
import argparse
import os

import _path
import tensorflow as tf

from fetal_kd.models import densenet, mobilenet
from fetal_kd.utils.experiment import (add_common_arguments, create_file_writer, evaluate_model,
                                       get_experiment_folder, get_input_tensor, load_dataset, start_experiment)
from fetal_kd.utils.metrics import plot_history
from fetal_kd.utils.optimizer import get_teacher_optimizer


def train_model(dict_parameters, dataset, folder):

    networks = {"densenet169": densenet, "mobilenet": mobilenet}
    network = networks[dict_parameters["architecture"]]

    model = network.get_model(dict_parameters, get_input_tensor(
        dict_parameters), exclude_last=False, weights="imagenet")

    # compile and train model
    callback = tf.keras.callbacks.EarlyStopping(
        patience=dict_parameters["patience"])

    tensorboard_log_dir = os.path.join(folder, "tensorboard")
    create_file_writer(tensorboard_log_dir, dataset)
    tensorboard_callback = tf.keras.callbacks.TensorBoard(
        log_dir=tensorboard_log_dir, histogram_freq=1)

    # save_best_only is False for DenseNet169: the weights of the last epoch are kept
    checkpoint_filepath = os.path.join(folder, "weights.hdf5")
    model_checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
        filepath=checkpoint_filepath,
        save_weights_only=True,
        monitor='val_accuracy',
        mode='max',
        save_best_only=dict_parameters["save_best_only"])

    model.compile(optimizer=get_teacher_optimizer(dict_parameters["lr"], dict_parameters["wd"]),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(), metrics=['accuracy'])

    history = model.fit(dataset.train, validation_data=dataset.validation, epochs=dict_parameters["epochs"], callbacks=[
                        callback, tensorboard_callback, model_checkpoint_callback])

    model.load_weights(checkpoint_filepath)
    return model, history


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--alpha-mobilenet", type=float,
                        help="width of MobileNet")
    dict_parameters = start_experiment(parser.parse_args())

    folder = get_experiment_folder(dict_parameters)
    dataset = load_dataset(dict_parameters)

    model, history = train_model(dict_parameters, dataset, folder)

    plot_history(history, folder)
    evaluate_model(model, dataset, dict_parameters, folder)
