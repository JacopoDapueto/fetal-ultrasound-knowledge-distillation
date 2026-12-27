import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas

from fetal_kd.utils.metrics import balanced_accuracy, compute_confusion, plot_confusion


class ConfusionMatrixCallback(tf.keras.callbacks.Callback):
    """Log the confusion matrices when log_monitor improves."""

    def __init__(self, dataset, dict_parameters, log_monitor, file_writer):
        super(ConfusionMatrixCallback, self).__init__()
        self.dataset = dataset
        self.dict_parameters = dict_parameters
        self.best_accuracy = 0.0
        self.log_monitor = log_monitor
        self.file_writer = file_writer

    def on_train_begin(self, logs=None):
        self.best_accuracy = 0.0

    def on_epoch_end(self, epoch, logs=None):
        current_accuracy = logs[self.log_monitor]
        if self.best_accuracy >= current_accuracy:
            return
        self.best_accuracy = current_accuracy

        for name, data in [("train", self.dataset.train), ("validation", self.dataset.validation), ("test", self.dataset.test)]:

            matrix, _ = compute_confusion(
                data, self.dataset, self.model, self.dict_parameters)
            fig = plot_confusion(
                matrix, self.dataset.label_list, name + " set")
            canvas = FigureCanvas(fig)
            canvas.draw()
            image = np.asarray(canvas.buffer_rgba())[np.newaxis, :, :, :3]
            plt.close(fig)

            with self.file_writer.as_default():
                tf.summary.image("Confusion matrix: " + name, image,
                                 max_outputs=16, step=epoch)


class ConfusionMatrixMetricCallback(tf.keras.callbacks.Callback):
    """Log the balanced accuracy at each epoch."""

    def __init__(self, dataset, dict_parameters, file_writer):
        super(ConfusionMatrixMetricCallback, self).__init__()
        self.dataset = dataset
        self.dict_parameters = dict_parameters
        self.file_writer = file_writer

    def on_epoch_end(self, epoch, logs=None):
        for name, data in [("training", self.dataset.train), ("validation", self.dataset.validation)]:
            matrix, _ = compute_confusion(
                data, self.dataset, self.model, self.dict_parameters)
            mean, std = balanced_accuracy(matrix)

            with self.file_writer.as_default():
                tf.summary.scalar(
                    "Mean accuracy confusion matrix: " + name, mean, step=epoch)
