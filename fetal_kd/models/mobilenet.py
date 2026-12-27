import tensorflow as tf


# exclude_last to remove the softmax layer
def get_model(dict_params, inputs, exclude_last=True, weights=None):

    # alpha_mobilenet is the width of the network: 0.25, 0.75 or 1.0
    model = tf.keras.applications.mobilenet.MobileNet(
        include_top=False, weights=weights, input_tensor=inputs,
        input_shape=(dict_params["IMG_SIZE"], dict_params["IMG_SIZE"], 3), pooling="avg", classes=dict_params["num_classes"], alpha=dict_params["alpha_mobilenet"]
    )

    denselayer = tf.keras.layers.Dense(
        dict_params["num_classes"], activation="softmax" if not exclude_last else None)(model.layers[-1].output)

    return tf.keras.Model(inputs=model.inputs, outputs=denselayer)
