"""SonoNet (Baumgartner et al., 2017) and SmallNet, its smaller version used as student."""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# exclude_last to remove the softmax layer
def get_SonoNetN(dict_params, inputs, exclude_last=True):

    n_filters = dict_params["n_filters"]
    initializer = "glorot_uniform"

    x = layers.Lambda(lambda x: tf.reshape(x[:, :, :, 0], [
        dict_params["batch_size"], dict_params["IMG_SIZE"], dict_params["IMG_SIZE"], 1]))(inputs)  # from 3 channels to 1

    x = layers.Conv2D(n_filters, (3, 3), padding="same",
                      kernel_initializer=initializer)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    x = layers.Conv2D(n_filters, (3, 3), padding="same",
                      kernel_initializer=initializer)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    x = layers.MaxPooling2D(pool_size=(
        2, 2), strides=(2, 2), padding="same")(x)

    x = layers.Conv2D(n_filters * 2, (3, 3), padding="same",
                      kernel_initializer=initializer)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    x = layers.Conv2D(n_filters * 2, (3, 3), padding="same",
                      kernel_initializer=initializer)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    x = layers.MaxPooling2D(pool_size=(
        2, 2), strides=(2, 2), padding="same")(x)

    x = layers.Conv2D(n_filters * 4, (3, 3), padding="same",
                      kernel_initializer=initializer)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    x = layers.Conv2D(n_filters * 4, (3, 3), padding="same",
                      kernel_initializer=initializer)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    x = layers.Conv2D(n_filters * 4, (3, 3), padding="same",
                      kernel_initializer=initializer)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    x = layers.MaxPooling2D(pool_size=(
        2, 2), strides=(2, 2), padding="same")(x)

    x = layers.Conv2D(n_filters * 8, (3, 3), padding="same",
                      kernel_initializer=initializer)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    x = layers.Conv2D(n_filters * 8, (3, 3), padding="same",
                      kernel_initializer=initializer)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    x = layers.Conv2D(n_filters * 8, (3, 3), padding="same",
                      kernel_initializer=initializer)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    x = layers.MaxPooling2D(pool_size=(
        2, 2), strides=(2, 2), padding="same")(x)

    x = layers.Conv2D(n_filters * 8, (3, 3), padding="same",
                      kernel_initializer=initializer)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    x = layers.Conv2D(n_filters * 8, (3, 3), padding="same",
                      kernel_initializer=initializer)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    x = layers.Conv2D(n_filters * 8, (3, 3), padding="same",
                      kernel_initializer=initializer)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    x = layers.Conv2D(n_filters * 4, (1, 1), padding="same",
                      kernel_initializer=initializer)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    x = layers.Conv2D(dict_params["num_classes"], (1, 1), strides=(
        2, 2), padding="same", kernel_initializer=initializer)(x)  # feature map
    x = layers.BatchNormalization()(x)
    x = layers.Activation(keras.activations.linear)(x)

    outputs = layers.GlobalAveragePooling2D()(x)

    if not exclude_last:
        outputs = layers.Softmax()(outputs)

    return tf.keras.Model(inputs=inputs, outputs=outputs)


def get_SonoNetSmall(dict_params, inputs, exclude_last=True):

    n_filters = dict_params["n_filters"]  # 32, 16, 8, 4
    initializer = "glorot_uniform"

    x = layers.Lambda(lambda x: tf.reshape(x[:, :, :, 0], [
        dict_params["batch_size"], dict_params["IMG_SIZE"], dict_params["IMG_SIZE"], 1]))(inputs)  # from 3 channels to 1

    x = layers.Conv2D(n_filters, (7, 7), strides=(2, 2),
                      padding="same", kernel_initializer=initializer)(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D(pool_size=(
        2, 2), strides=(2, 2), padding="same")(x)

    x = layers.Conv2D(n_filters * 2, (5, 5), strides=(2, 2),
                      padding="same", kernel_initializer=initializer)(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D(pool_size=(
        2, 2), strides=(2, 2), padding="same")(x)

    x = layers.Conv2D(n_filters * 4, (3, 3), strides=(1, 1),
                      padding="same", kernel_initializer=initializer)(x)
    x = layers.ReLU()(x)
    x = layers.Conv2D(n_filters * 4, (3, 3), strides=(1, 1),
                      padding="same", kernel_initializer=initializer)(x)
    x = layers.ReLU()(x)

    x = layers.Conv2D(n_filters * 2, (1, 1), strides=(1, 1),
                      padding="same", kernel_initializer=initializer)(x)
    x = layers.ReLU()(x)

    x = layers.Conv2D(dict_params["num_classes"], (1, 1), strides=(
        1, 1), padding="same", kernel_initializer=initializer)(x)  # feature map
    x = layers.Activation(keras.activations.linear)(x)

    outputs = layers.GlobalAveragePooling2D()(x)

    if not exclude_last:
        outputs = layers.Softmax()(outputs)

    return tf.keras.Model(inputs=inputs, outputs=outputs)


# return all layers conv2d RELU
def get_relu_layers(model):
    # get all relu and then sample
    relu_list = []
    for layer in model.layers:
        if "re" in layer.name and "lu" in layer.name:
            relu_list.append(layer)

    return relu_list


# return n layers conv2d RELU evenly separated
def get_layers(model, n):
    
    relu_list = get_relu_layers(model)
    if n > len(relu_list):
        n = len(relu_list)
    print("Number of layer considered (SonoNet): ",
          len(relu_list[::len(relu_list)//n]))
    return relu_list[::len(relu_list)//n]


def get_first_layer(model):
    relu_list = get_relu_layers(model)
    return relu_list[0]


def get_last_layer(model):
    relu_list = get_relu_layers(model)
    return relu_list[-1]


def get_central_layer(model):
    relu_list = get_relu_layers(model)

    n = len(relu_list)
    return relu_list[n//2]
