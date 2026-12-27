"""Distillation of the paper: logits and hand-crafted association of the layers."""
import tensorflow as tf

from fetal_kd.distillers.feature_kd import FeatureDistiller, align_features, get_Proj


class HandCraftedKD(FeatureDistiller):
    """The i-th layer of the student is associated with the i-th layer of the teacher."""

    def __init__(self, student, teacher, input_tensor, layers_teacher, layers_student):
        assert len(layers_teacher) == len(layers_student)
        super(HandCraftedKD, self).__init__(
            student, teacher, input_tensor, layers_teacher, layers_student)

        # Initialize funtion Proj(.,.) to project all the student layers into the layers of the teacher
        # the number of filters is the last dimension
        self.Proj_list = [get_Proj(t.output.get_shape().as_list()[-1])
                          for t in self.layer_t_list]

    def get_additional_networks(self):
        return list(self.Proj_list)

    def compute_feature_loss(self, features_student, features_teacher, training):

        feature_loss = 0
        n_features = len(features_student)
        for s, t, proj in zip(features_student, features_teacher, self.Proj_list):
            proj_student, target = align_features(s, t, proj, training)
            feature_loss += tf.math.reduce_sum(
                self.feature_loss_fn(target, proj_student))

        # this average is not in the paper
        return feature_loss / (1.0 * (n_features**2 + self.batch_size))
