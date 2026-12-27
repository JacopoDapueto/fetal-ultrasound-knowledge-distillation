import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sn
import tensorflow as tf


# confusion matrix normalized by row, and number of images classified correctly
def compute_confusion(data, dataset, model, dict_parameters):

    predicted_list = []
    true_list = []
    for x, y in data:
        predicted = model.predict(x, dict_parameters["batch_size"])
        true_list.append(y)
        predicted_list.append(predicted)

    n_labels = len(dataset.label_list)
    matrix = tf.math.confusion_matrix([y for true in true_list for y in true], [
        tf.math.argmax(y) for predicted in predicted_list for y in predicted], num_classes=n_labels).numpy().astype('float64')

    accuracy = np.trace(matrix) / np.sum(matrix)

    # normalize confusion matrix
    for i in range(n_labels):
        # M[i,j] stands for Element of real class i was classified as j
        sum = np.sum(matrix[i, :])
        matrix[i, :] = matrix[i, :] / sum

    return matrix, accuracy


# balanced accuracy: mean (and std) of the diagonal of the confusion matrix
def balanced_accuracy(matrix):
    return np.mean(np.diag(matrix)), np.std(np.diag(matrix))


# plot confuion matrix
def plot_confusion(matrix, label_list, title, path=None):

    df_cm = pd.DataFrame(matrix, label_list, label_list)

    # matrix of bool values, True if different from Zero
    annot_pd = df_cm.applymap(lambda x:  "{:.2%}".format(
        x) if round(x, 3) != 0.000 else '')

    mean_acc, std_acc = balanced_accuracy(matrix)

    fig = plt.figure(figsize=(10, 7))

    sn.set(font_scale=1.0)  # label size
    sn.heatmap(df_cm, annot=annot_pd, annot_kws={
               "size": 15}, fmt='s', vmin=0, vmax=1, cmap="Blues")  # font size

    plt.title(
        "Mean acc: {:.2%} - Std: {:.2%} - {}".format(mean_acc, std_acc, title))

    if path is not None:
        plt.savefig(path)
    return fig


# one plot for each quantity in the history, together with its validation
def plot_history(history, folder):

    os.makedirs(folder, exist_ok=True)

    for name in [k for k in history.history if not k.startswith("val_") and k != "lr"]:
        plt.figure(figsize=(10, 7))
        plt.plot(history.history[name])
        legend = ['train']
        if "val_" + name in history.history:
            plt.plot(history.history["val_" + name])
            legend.append('val')
        plt.title(name)
        plt.xlabel('epoch')
        plt.legend(legend, loc='upper left')
        plt.savefig(os.path.join(folder, name + ".png"))
        plt.close()
