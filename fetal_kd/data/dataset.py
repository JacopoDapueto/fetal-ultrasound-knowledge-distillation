import os

import numpy as np
import tensorflow as tf

from fetal_kd.data.augmentation import us_classification_augmentation


class Dataset():
    """FETAL_PLANES_DB with the official train/test split.

    The last 10% of the training rows of the csv file is used as validation set.
    """

    def __init__(self, dict_params):

        # parameters
        self.dataset_folder = dict_params["dataset_folder"]
        self.csv_name = dict_params["csv_name"]
        self.IMG_SIZE = dict_params["IMG_SIZE"]
        self.batch_size = dict_params["batch_size"]

        self.dict_params = dict_params

        # attributes
        self.train_size = None
        self.validation_size = None
        self.test_size = None
        self.label_list = None
        self.dict_labels = None

        # datasets
        self.train = None
        self.validation = None
        self.test = None

    def load_data(self, class_idx=None, shuffle_train=True):

        # columns: image name, plane, train
        data = tf.data.experimental.CsvDataset(os.path.join(self.dataset_folder, self.csv_name), [
                                               tf.string, tf.string, tf.int64], header=True, select_cols=[0, 2, 6])

        train_csv = data.filter(
            lambda name, plane, train: tf.cast(train, tf.bool))
        test_csv = data.filter(
            lambda name, plane, train: not tf.cast(train, tf.bool))

        self.test_size = len(
            [1 for x in test_csv.map(lambda name, plane, train: name)])

        self.label_list = np.unique(
            [x.numpy().decode("UTF-8") for x in data.map(lambda name, plane, train: plane)])

        # associate a number to each label...
        self.dict_labels = {label: i for i,
                            label in enumerate(self.label_list)}

        print("Labels: ", self.dict_labels)

        # images and preprocessing
        train_data, test_data = load_images(
            self.label_list, train_csv, test_csv, self.dict_params)

        # if class_index is not None, load only a certain class
        if class_idx is not None:
            train_data = train_data.filter(lambda x, y: y == class_idx)
            test_data = test_data.filter(lambda x, y: y == class_idx)

        dim = len([1 for x in train_data.map(lambda x, y: 1)])

        # split into train and validation sets
        self.train_size = int(0.9 * dim)
        self.validation_size = dim - self.train_size

        self.train = train_data.take(self.train_size)  # 90% training set
        # remaining 10% validation set
        self.validation = train_data.skip(self.train_size)

        # augment data
        self.train = prepare(self.train, self.batch_size,
                             shuffle=shuffle_train, augment=True)

        self.validation = prepare(self.validation, self.batch_size)
        self.test = prepare(test_data, self.batch_size)


# return the image and the label
def process_path(name, label, list_label, dict_parameters):

    # load the raw data from the file as a string
    path = tf.strings.join(
        [dict_parameters["dataset_folder"], "Images", name], separator="/")
    path = tf.strings.join([path, "png"], separator=".")

    img = tf.io.read_file(path)

    # convert the compressed string to a uint8 tensor
    img = decode_img(img)

    img = tf.image.resize_with_pad(
        img, dict_parameters["IMG_SIZE"], dict_parameters["IMG_SIZE"])

    # get corresponding index of the label
    index = tf.math.argmax(tf.cast((label == list_label), tf.int32))

    return img, index


def decode_img(img):
    img = tf.image.decode_png(img, channels=3)
    return img


# prepare the data before training
def prepare(ds, batch_size=32, shuffle=False, augment=False):

    ds = ds.cache()

    if shuffle:
        ds = ds.shuffle(1000)

    # Use data augmentation only on the training set
    if augment:
        ds = ds.map(lambda x, y: us_classification_augmentation(x, y))
    else:
        ds = ds.map(lambda x, y: (x / 255, y))

    # the last incomplete batch is dropped, also for validation and test
    ds = ds.batch(batch_size, drop_remainder=True)

    # Use buffered prefecting on all datasets
    return ds.prefetch(buffer_size=tf.data.experimental.AUTOTUNE)


# load images from file path
def load_images(list_label, train_pd, test_pd, dict_parameters):

    # load and preprocess train data
    XY_train = train_pd.map(lambda name, label, _: process_path(
        name, label, list_label, dict_parameters))

    # load and preprocess test data
    XY_test = test_pd.map(lambda name, label, _: process_path(
        name, label, list_label, dict_parameters))

    return XY_train, XY_test
