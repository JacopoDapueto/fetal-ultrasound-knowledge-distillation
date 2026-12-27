"""Cross-Layer Distillation with Semantic Calibration (Chen et al., AAAI 2021).

TensorFlow version written by Jacopo Dapueto following the PyTorch code of the authors
https://github.com/DefangChen/SemCKD
Their repository states no licence: this file is NOT covered by the MIT licence of this repository.
get_MLP and Normalize come from https://github.com/HobbitLong/RepDistiller, used by SemCKD
(BSD 2-Clause, Copyright (c) 2020, Yonglong Tian). See THIRD_PARTY_LICENSES.md.
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from fetal_kd.distillers.feature_kd import FeatureDistiller, align_features, get_Proj


class SemCKD(FeatureDistiller):
    """All the layers of the student are associated with all the layers of the teacher by attention."""

    def compile(self, *args, temperature_attention=2, factor=4, **kwargs):
        super(SemCKD, self).compile(*args, **kwargs)

        self.temperature_attention = temperature_attention

        # Initialize MLP-Q and MLP-K, factor is for the attention allocation
        self.MLPQ_list = [get_MLP(self.batch_size//factor)
                          for i in range(len(self.layer_s_list))]
        self.MLPK_list = [get_MLP(self.batch_size//factor)
                          for i in range(len(self.layer_t_list))]

        # Initialize funtion Proj(.,.) to project all the student layers into the layers of the teacher
        # the number of filters is the last dimension
        self.Proj_list = [[get_Proj(t.output.get_shape().as_list()[-1])
                           for t in self.layer_t_list] for s in self.layer_s_list]

    def get_additional_networks(self):
        return list(self.MLPQ_list) + list(self.MLPK_list) + \
            [proj for proj_s in self.Proj_list for proj in proj_s]

    def compute_feature_loss(self, features_student, features_teacher, training):

        # Compute similarity matricies As At and perform Attention allocation
        weights = self.self_attention(
            features_student, features_teacher, training)

        # there is a weight for each batch, layer of the student and layer of the teacher
        batch_size, n_teacher, n_student = weights.get_shape().as_list()
        semckd_loss = 0
        for i in range(n_student):
            for j in range(n_teacher):
                #  Align feature maps by projections
                proj_student, target = align_features(
                    features_student[i], features_teacher[j], self.Proj_list[i][j], training)
                loss = self.feature_loss_fn(target, proj_student)
                w_loss = weights[:, j, i] * loss

                semckd_loss += tf.math.reduce_sum(w_loss)

        # this average is not in the paper
        return semckd_loss / (1.0 * (n_teacher + n_student + batch_size))

    # (list of) feature maps of the student and the teacher
    def self_attention(self, feature_s, feature_t, training=True):
        # compute similarity matrix for each feature maps

        # Similarity in student
        As_list = []
        for feature in feature_s:
            # reshape to make b×c×h×w --> b×chw (see the paper)
            feature = tf.reshape(feature, [self.batch_size, -1])
            As = tf.linalg.matmul(feature, feature, transpose_b=True)
            As_list.append(As)

        # Similarity in teacher
        At_list = []
        for feature in feature_t:
            # reshape to make b×c×h×w --> b×chw (see the paper)
            feature = tf.reshape(feature, [self.batch_size, -1])
            At = tf.linalg.matmul(feature, feature, transpose_b=True)
            At_list.append(At)

        # Train MLP-Q and MLP-K
        keys = tf.stack([MLPK(At, training=training)
                         for MLPK, At in zip(self.MLPK_list, At_list)], -1)
        queries = tf.stack([MLPQ(As, training=training)
                            for MLPQ, As in zip(self.MLPQ_list, As_list)], -1)

        # compute alpha for each couple of layers (student, teacher)
        energy = tf.matmul(keys, queries, transpose_a=True)
        # alpha --> attentions
        alpha = tf.nn.softmax(energy / self.temperature_attention, axis=-1)
        return alpha


def Normalize(x, power=2):
    norm = tf.pow(x, power)
    norm = tf.math.reduce_sum(norm, axis=1, keepdims=True)
    norm = tf.pow(norm, 1.0 / power)
    out = tf.divide(x, norm)

    return out


# Multi-Layer Perceptron (MLP)
def get_MLP(dim_out=128):
    MLP = keras.Sequential([

        # reshape with first dimension as the batch size
        layers.Lambda(lambda x: tf.reshape(
            x, [x.get_shape().as_list()[0], -1])),

        tf.keras.layers.Dense(2 * dim_out),
        layers.ReLU(),
        tf.keras.layers.Dense(dim_out),

        layers.Lambda(lambda x: Normalize(x)),
    ])
    return MLP
