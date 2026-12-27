import fetal_kd.models.densenet169 as densenet
import fetal_kd.models.mobilenet as mobilenet
import fetal_kd.models.sononet as sononet


def get_model(architecture, dict_params, inputs, exclude_last=True):
    """Build a network with random weights.

    architecture: densenet169, mobilenet, sononet64 or sononet. With sononet the
    size is given by n_filters, and small_model selects SmallNet.
    exclude_last removes the softmax, as needed by the distillation.
    """
    if architecture == "densenet169":
        return densenet.get_model(dict_params, inputs, exclude_last)

    if architecture == "mobilenet":
        return mobilenet.get_model(dict_params, inputs, exclude_last)

    if architecture == "sononet64":
        return sononet.get_SonoNetN(dict(dict_params, n_filters=64), inputs, exclude_last)

    if architecture == "sononet":
        if not dict_params["small_model"]:
            return sononet.get_SonoNetN(dict_params, inputs, exclude_last)
        return sononet.get_SonoNetSmall(dict_params, inputs, exclude_last)

    raise ValueError("Unknown architecture: {}".format(architecture))
