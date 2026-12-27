"""Train a SonoNet or a SmallNet without distillation."""
import argparse
import os

import _path
import tensorflow as tf
from tensorflow import keras

from fetal_kd.models import get_model
from fetal_kd.utils.experiment import (add_common_arguments, create_file_writer, evaluate_model,
                                       get_experiment_folder, get_input_tensor, load_dataset, start_experiment)
from fetal_kd.utils.metrics import plot_history


def train_model(dict_parameters, dataset, folder):

    model = get_model("sononet", dict_parameters,
                      get_input_tensor(dict_parameters), exclude_last=False)

    # compile and train model
    # save the weights with the lowest validation loss
    checkpoint_filepath = os.path.join(folder, "weights.hdf5")
    model_checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
        filepath=checkpoint_filepath,
        save_weights_only=True,
        monitor='val_loss',
        mode='min',
        save_best_only=True)

    tensorboard_log_dir = os.path.join(folder, "tensorboard")
    create_file_writer(tensorboard_log_dir, dataset)
    tensorboard_callback = tf.keras.callbacks.TensorBoard(
        log_dir=tensorboard_log_dir, histogram_freq=1)

    model.compile(optimizer=keras.optimizers.Adam(learning_rate=dict_parameters["lr"]),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(), metrics=['accuracy'])

    history = model.fit(dataset.train, validation_data=dataset.validation, epochs=dict_parameters["epochs"], callbacks=[
        model_checkpoint_callback, tensorboard_callback])

    # load the best
    model.load_weights(checkpoint_filepath)
    return model, history


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--epochs", type=int)
    dict_parameters = start_experiment(parser.parse_args())

    folder = get_experiment_folder(dict_parameters)
    dataset = load_dataset(dict_parameters)

    model, history = train_model(dict_parameters, dataset, folder)

    plot_history(history, folder)
    evaluate_model(model, dataset, dict_parameters, folder)
