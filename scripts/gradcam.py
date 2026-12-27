"""Grad-CAM heatmaps of the first test images of a class."""
import argparse

import _path

from fetal_kd.gradcam import GradCAM
from fetal_kd.models import get_model
from fetal_kd.utils.experiment import (add_common_arguments, get_experiment_folder, get_input_tensor,
                                       load_dataset, start_experiment)

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser)
    parser.set_defaults(batch_size=6)  # number of images
    parser.add_argument("--weights", required=True)
    parser.add_argument("--class-index", type=int, default=0,
                        help="0 abdomen, 1 brain, 2 femur, 3 thorax, 4 cervix, 5 other")
    dict_parameters = start_experiment(parser.parse_args())

    folder = get_experiment_folder(dict_parameters)

    # load only one class
    dataset = load_dataset(
        dict_parameters, class_idx=dict_parameters["class_index"])
    img = next(iter(dataset.test))[0]  # only one batch

    model = get_model(dict_parameters.get("architecture", "sononet"), dict_parameters,
                      get_input_tensor(dict_parameters), exclude_last=False)
    model.load_weights(dict_parameters["weights"])

    explainer = GradCAM()
    heatmap = explainer.explain(
        (img, None),
        model,
        class_index=dict_parameters["class_index"],
        layer_name=None,  # use the last 4D layer by default
        use_guided_grads=False,
    )

    explainer.save(heatmap, folder, "gradcam-{}.png".format(
        dataset.label_list[dict_parameters["class_index"]].replace(" ", "_")))
