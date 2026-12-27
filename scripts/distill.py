"""Train a student with BasicKD, SemCKD or the hand-crafted distillation of the paper."""
import argparse
import os

import _path
import tensorflow as tf
import tensorflow_addons as tfa
from tensorflow import keras

from fetal_kd.distillers import Distiller, HandCraftedKD, SemCKD
from fetal_kd.models import densenet, get_model, sononet
from fetal_kd.utils.callbacks import ConfusionMatrixCallback, ConfusionMatrixMetricCallback
from fetal_kd.utils.experiment import (add_common_arguments, create_file_writer, evaluate_model,
                                       get_experiment_folder, get_input_tensor, load_dataset, start_experiment)
from fetal_kd.utils.metrics import plot_history


# layers of the teacher and of the student used by the methods based on the feature maps
def select_layers(dict_parameters, teacher, student):

    is_densenet = dict_parameters["teacher"] == "densenet169"

    if dict_parameters["method"] == "semckd":
        teacher_network = densenet if is_densenet else sononet
        return teacher_network.get_layers(teacher, dict_parameters["n_layer_teacher"]), \
            sononet.get_layers(student, dict_parameters["n_layer_student"])

    # select first and last layer
    if dict_parameters["associations"] == 2:
        # the last RELU of a convolutional block, not the last one of DenseNet169 as below
        teacher_network = densenet if is_densenet else sononet
        return [teacher_network.get_first_layer(teacher), teacher_network.get_last_layer(teacher)], \
            [sononet.get_first_layer(student), sononet.get_last_layer(student)]

    # select first, central and last layer
    return [sononet.get_first_layer(teacher), sononet.get_central_layer(teacher), sononet.get_last_layer(teacher)], \
        [sononet.get_first_layer(student), sononet.get_central_layer(student), sononet.get_last_layer(student)]


def get_distiller(dict_parameters, teacher, student, input_tensor):

    # BasicKD
    if dict_parameters["method"] == "basic":
        model = Distiller(student=student, teacher=teacher)
        model.compile(
            optimizer=keras.optimizers.Adam(
                learning_rate=dict_parameters["lr"]),
            metrics=[keras.metrics.SparseCategoricalAccuracy()],
            student_loss_fn=keras.losses.SparseCategoricalCrossentropy(
                from_logits=True),
            distillation_loss_fn=keras.losses.KLDivergence(),
            alpha=dict_parameters["alpha"],
            temperature=dict_parameters["temperature"],
        )
        return model

    layers_teacher, layers_student = select_layers(
        dict_parameters, teacher, student)

    arguments = {}
    if dict_parameters["method"] == "semckd":
        method = SemCKD
        arguments["temperature_attention"] = dict_parameters["temperature_attention"]
    else:
        method = HandCraftedKD

    model = method(student=student, teacher=teacher, input_tensor=input_tensor,
                   layers_teacher=layers_teacher, layers_student=layers_student)

    model.compile(
        # optimizer with weight decay
        optimizer=tfa.optimizers.AdamW(
            learning_rate=dict_parameters["lr"], weight_decay=dict_parameters["wd"]),
        metrics=[keras.metrics.SparseCategoricalAccuracy()],
        student_loss_fn=keras.losses.SparseCategoricalCrossentropy(
            from_logits=True),
        distillation_loss_fn=keras.losses.KLDivergence(),
        feature_loss_fn=tf.keras.losses.MeanSquaredError(),
        batch_size=dict_parameters['batch_size'],
        alpha_1=dict_parameters["alpha_1"],
        alpha_2=dict_parameters["alpha_2"],
        beta=dict_parameters["beta"],
        temperature_kd=dict_parameters["temperature"],
        **arguments
    )
    return model


def get_callbacks(dict_parameters, dataset, folder, checkpoint_filepath):

    # save the weights of the student with the highest validation accuracy
    model_checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
        filepath=checkpoint_filepath,
        save_weights_only=True,
        monitor='val_sparse_categorical_accuracy',
        mode='max',
        save_best_only=True)

    tensorboard_log_dir = os.path.join(folder, "tensorboard")
    file_writer = create_file_writer(tensorboard_log_dir, dataset)
    tensorboard_callback = tf.keras.callbacks.TensorBoard(
        log_dir=tensorboard_log_dir, histogram_freq=0)

    callbacks = [tensorboard_callback, model_checkpoint_callback]

    if dict_parameters["method"] == "basic":
        callbacks.append(tf.keras.callbacks.EarlyStopping(
            patience=dict_parameters["patience"], monitor='val_overall_loss', mode='min'))
    else:
        callbacks.append(tf.keras.callbacks.EarlyStopping(
            patience=dict_parameters["patience"], monitor='val_sparse_categorical_accuracy', mode='max'))
        callbacks.append(tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_sparse_categorical_accuracy', factor=0.1, patience=dict_parameters["patience_lr"], mode='max'))

    callbacks.append(ConfusionMatrixMetricCallback(
        dataset, dict_parameters, file_writer))
    callbacks.append(ConfusionMatrixCallback(
        dataset, dict_parameters, "val_sparse_categorical_accuracy", file_writer))

    return callbacks


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.add_argument("--teacher-weights", required=True,
                        help="weights of the teacher, from train_teacher.py or train_student.py")
    parser.add_argument(
        "--method", choices=["basic", "semckd", "handcrafted"])
    parser.add_argument("--associations", type=int, choices=[2, 3],
                        help="number of associated layers, only for handcrafted")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--wd", type=float)
    parser.add_argument("--alpha", type=float,
                        help="weight of the student loss, only for basic")
    parser.add_argument("--beta", type=float,
                        help="weight of the loss on the feature maps")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--temperature-attention",
                        type=float, help="only for semckd")
    dict_parameters = start_experiment(parser.parse_args())

    folder = get_experiment_folder(dict_parameters)
    dataset = load_dataset(dict_parameters)

    # DISTILLATION START
    input_tensor = get_input_tensor(dict_parameters)

    # the networks have no softmax, the distiller needs logits
    teacher = get_model(
        dict_parameters["teacher"], dict_parameters, input_tensor)
    teacher.load_weights(dict_parameters["teacher_weights"])

    student = get_model("sononet", dict_parameters, input_tensor)

    # Initialize and compile distiller
    model = get_distiller(dict_parameters, teacher, student, input_tensor)

    checkpoint_filepath = os.path.join(folder, "weights.hdf5")
    history = model.fit(dataset.train, validation_data=dataset.validation, epochs=dict_parameters["epochs"],
                        callbacks=get_callbacks(dict_parameters, dataset, folder, checkpoint_filepath))

    # load the best
    model.load_weights(checkpoint_filepath)
    # DISTILLATION END

    plot_history(history, folder)
    evaluate_model(model, dataset, dict_parameters, folder)
