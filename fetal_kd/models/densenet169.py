import tensorflow as tf


# exclude_last to remove the softmax layer
def get_model(dict_params, inputs, exclude_last=True, weights=None):

    model = tf.keras.applications.densenet.DenseNet169(
        include_top=False, weights=weights, input_tensor=inputs,
        input_shape=(dict_params["IMG_SIZE"], dict_params["IMG_SIZE"], 3), pooling="avg", classes=dict_params["num_classes"]
    )

    # replace last softmax layer with no activation if exclude_last
    denselayer = tf.keras.layers.Dense(
        dict_params["num_classes"], activation="softmax" if not exclude_last else None)(model.layers[-1].output)

    return tf.keras.Model(inputs=model.inputs,
                          outputs=denselayer, name="densenet169")


# return all layers conv2d RELU
def get_relu_layers(model):
    # get all relu and then sample
    relu_list = []
    for layer in model.layers:
        if "conv" in layer.name and "relu" in layer.name:
            relu_list.append(layer)

    return relu_list


# return n layers conv2d RELU evenly separated
def get_layers(model, n):

    relu_list = get_relu_layers(model)
    if n > len(relu_list):
        n = len(relu_list)

    print("Number of layer considered (DenseNet169): ",
          len(relu_list[::len(relu_list)//n]))
    return relu_list[::len(relu_list)//n]


def get_first_layer(model):
    relu_list = get_relu_layers(model)
    return relu_list[0]


def get_last_layer(model):
    relu_list = get_relu_layers(model)
    return relu_list[-1]
