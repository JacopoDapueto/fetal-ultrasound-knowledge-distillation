"""Distillation of the logits and of the feature maps, used by the hand-crafted method of the paper and by SemCKD.

The training and test steps are adapted from the Keras example "Knowledge Distillation"
by Kenneth Borup, https://keras.io/examples/vision/knowledge_distillation/
Licensed under the Apache License 2.0, see THIRD_PARTY_LICENSES.md.
Changes: loss on the feature maps, additional networks trained with the student.
"""
import tensorflow as tf
import tensorflow_addons as tfa
from tensorflow import keras
from tensorflow.keras import layers


# Assuming Teacher and Student don't have a final layer with Softmax...Distiller needs logits
class FeatureDistiller(keras.Model):
    def __init__(self, student, teacher, input_tensor, layers_teacher, layers_student):
        super(FeatureDistiller, self).__init__()
        self.teacher = teacher
        self.student = student
        self.student_to_save = tf.keras.models.clone_model(student)

        self.input_tensor = input_tensor

        self.layer_t_list = layers_teacher
        self.layer_s_list = layers_student

        # Define models so that with prediction returns also output of intermediate layers
        self.teacher = tf.keras.Model(inputs=self.input_tensor, outputs=[
                                      self.teacher.outputs, [l.output for l in self.layer_t_list]])

        self.student = tf.keras.Model(
            inputs=self.input_tensor, outputs=[self.student.outputs, [l.output for l in self.layer_s_list]])

    def compile(
        self,
        optimizer,
        metrics,
        student_loss_fn,
        distillation_loss_fn,
        feature_loss_fn,  # paper MSE
        batch_size,
        alpha_1=1.0,
        alpha_2=1.0,
        beta=100,
        temperature_kd=3,
    ):
        """ Configure the distiller.

        Args:
            optimizer: Keras optimizer for the student weights
            metrics: Keras metrics for evaluation
            student_loss_fn: Loss function of difference between student
                predictions and ground-truth
            distillation_loss_fn: Loss function of difference between soft
                student predictions and soft teacher predictions
            feature_loss_fn: Loss function of difference between the feature maps
            alpha_1: weight to student_loss_fn
            alpha_2: weight to distillation_loss_fn
            beta: weight to the loss on the feature maps
            temperature_kd: Temperature for softening probability distributions.
                Larger temperature gives softer distributions.
        """
        super(FeatureDistiller, self).compile(
            optimizer=optimizer, metrics=metrics)
        self.student_loss_fn = student_loss_fn
        self.distillation_loss_fn = distillation_loss_fn
        self.feature_loss_fn = feature_loss_fn
        self.alpha_1 = alpha_1
        self.alpha_2 = alpha_2
        self.beta = beta
        self.temperature_kd = temperature_kd

        self.batch_size = batch_size

    # loss on the feature maps, defined by each method
    def compute_feature_loss(self, features_student, features_teacher, training):
        raise NotImplementedError

    # additional networks to optimize together with the student
    def get_additional_networks(self):
        raise NotImplementedError

    def train_step(self, data):

        # Unpack data
        x, y = data

        # Forward pass of teacher
        teacher_predictions, features_teacher = self.teacher(x, training=False)
        teacher_predictions = teacher_predictions[0]  # a list of one element

        with tf.GradientTape() as tape:
            # Forward pass of student
            student_predictions, features_student = self.student(
                x, training=True)

            # a list of one element
            student_predictions = student_predictions[0]

            # Compute losses
            feature_loss = self.compute_feature_loss(
                features_student, features_teacher, True)

            logits_loss = self.compute_KlLoss(
                teacher_predictions, student_predictions)

            # cross entropy with the correct labels
            student_loss = self.student_loss_fn(y, student_predictions)
            loss = self.beta * feature_loss + self.alpha_2 * \
                logits_loss + self.alpha_1 * student_loss

        # Compute gradients and Get all variables to optimize
        all_trainable_vars = list(self.student.trainable_variables)
        for network in self.get_additional_networks():
            all_trainable_vars += network.trainable_variables

        gradients = tape.gradient(
            loss, all_trainable_vars, unconnected_gradients="zero")

        # Update weights
        self.optimizer.apply_gradients(zip(gradients, all_trainable_vars))

        # Update the metrics configured in `compile()`.
        self.compiled_metrics.update_state(y, student_predictions)

        # Return a dict of performance
        results = {m.name: m.result() for m in self.metrics}
        results.update(
            {"overall_loss": loss, "student_loss": student_loss,
                "distillation_loss": logits_loss, "feature_loss": feature_loss}
        )
        return results

    def test_step(self, data):
        # Unpack the data
        x, y = data

        # Compute predictions
        y_prediction, features_student = self.student(x, training=False)
        y_prediction = y_prediction[0]
        teacher_predictions, features_teacher = self.teacher(x, training=False)
        teacher_predictions = teacher_predictions[0]

        # Compute losses
        feature_loss = self.compute_feature_loss(
            features_student, features_teacher, False)

        logits_loss = self.compute_KlLoss(
            teacher_predictions, y_prediction)
        # cross entropy with the correct labels
        student_loss = self.student_loss_fn(y, y_prediction)

        loss = self.beta * feature_loss + self.alpha_2 * \
            logits_loss + self.alpha_1 * student_loss

        # Update the metrics.
        self.compiled_metrics.update_state(y, y_prediction)

        # Return a dict of performance
        results = {m.name: m.result() for m in self.metrics}
        results.update({"overall_loss": loss, "student_loss": student_loss,
                        "distillation_loss": logits_loss, "feature_loss": feature_loss})
        return results

    def predict(self, data, batch_size):
        self.student_to_save.set_weights(self.student.get_weights())
        student_predictions = self.student_to_save.predict(
            data, batch_size)
        return tf.nn.softmax(student_predictions)

    def save_weights(self, filepath, overwrite=True, save_format=None, options=None):
        self.student_to_save.set_weights(self.student.get_weights())
        self.student_to_save.save_weights(
            filepath, overwrite=overwrite, save_format=save_format, options=options)

    def load_weights(self, filepath, by_name=False, skip_mismatch=False, options=None):
        self.student_to_save.load_weights(
            filepath, by_name, skip_mismatch, options)
        self.student.set_weights(self.student_to_save.get_weights())

    # Loss of the basic KD (logits)
    def compute_KlLoss(self, teacher_predictions, student_predictions):
        distillation_loss = (self.temperature_kd ** 2) * self.distillation_loss_fn(
            tf.nn.softmax(teacher_predictions / self.temperature_kd, axis=1),
            tf.nn.softmax(student_predictions / self.temperature_kd, axis=1),
        )  # cross entropy with the soft targets (logits)

        return distillation_loss


# The design of the projection follows SemCKD (Chen et al., "Cross-Layer Distillation
# with Semantic Calibration", AAAI 2021), https://github.com/DefangChen/SemCKD


# average pooling of a feature map, only when it is larger than size x size
def pool_to(features, size, training):
    if features.shape[1] == size:
        return features
    return tfa.layers.AdaptiveAveragePooling2D((size, size))(features, training=training)


# bring the student and the teacher to the smaller size, then project the student
def align_features(student_map, teacher_map, projection, training=True):

    size = min(student_map.shape[1], teacher_map.shape[1])
    student_map = pool_to(student_map, size, training)
    teacher_map = pool_to(teacher_map, size, training)

    return projection(student_map, training=training), teacher_map


# convolutions 1x1, 3x3 and 1x1: the output has the channels of the teacher.
# The first two have twice the channels, batch normalization and ReLU
def get_Proj(teacher_channels):

    projection = keras.Sequential()
    for kernel_size in (1, 3):
        projection.add(layers.Conv2D(
            2 * teacher_channels, kernel_size, padding="same", use_bias=False))
        projection.add(layers.BatchNormalization())
        projection.add(layers.ReLU())
    projection.add(layers.Conv2D(teacher_channels, 1, use_bias=False))

    return projection
