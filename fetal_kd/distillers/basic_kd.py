"""BasicKD: distillation of the logits (Hinton et al., 2015).

Adapted from the Keras example "Knowledge Distillation" by Kenneth Borup
https://keras.io/examples/vision/knowledge_distillation/
Licensed under the Apache License 2.0, see THIRD_PARTY_LICENSES.md.
Changes: loss multiplied by temperature ** 2, overall loss and distillation loss
also computed in test_step, predict, save and load work on the student only.
"""
import tensorflow as tf
from tensorflow import keras


# Assuming Teacher and Student don't have a final layer with Softmax...Distiller needs logits
class Distiller(keras.Model):
    def __init__(self, student, teacher):
        super(Distiller, self).__init__()
        self.teacher = teacher
        self.student = student

    def compile(
        self,
        optimizer,
        metrics,
        student_loss_fn,
        distillation_loss_fn,
        # best results were generally obtained by using a condiderably lower weight on the second objective function (this alpha should be low)
        alpha=0.1,
        temperature=3,
    ):
        """ Configure the distiller.

        Args:
            optimizer: Keras optimizer for the student weights
            metrics: Keras metrics for evaluation
            student_loss_fn: Loss function of difference between student
                predictions and ground-truth
            distillation_loss_fn: Loss function of difference between soft
                student predictions and soft teacher predictions
            alpha: weight to student_loss_fn and 1-alpha to distillation_loss_fn
            temperature: Temperature for softening probability distributions.
                Larger temperature gives softer distributions.
        """
        super(Distiller, self).compile(optimizer=optimizer, metrics=metrics)
        self.student_loss_fn = student_loss_fn
        self.distillation_loss_fn = distillation_loss_fn
        self.alpha = alpha
        self.temperature = temperature

    def train_step(self, data):
        # Unpack data
        x, y = data

        # Forward pass of teacher
        teacher_predictions = self.teacher(x, training=False)

        with tf.GradientTape() as tape:
            # Forward pass of student
            student_predictions = self.student(x, training=True)

            # Compute losses
            # cross entropy with the correct labels
            student_loss = self.student_loss_fn(y, student_predictions)
            distillation_loss = (self.temperature ** 2) * self.distillation_loss_fn(
                tf.nn.softmax(teacher_predictions / self.temperature, axis=1),
                tf.nn.softmax(student_predictions / self.temperature, axis=1),
            )  # cross entropy with the soft targets (logits)
            # weighted average of two different objective functions
            loss = self.alpha * student_loss + \
                (1 - self.alpha) * distillation_loss

        # Compute gradients
        trainable_vars = self.student.trainable_variables
        gradients = tape.gradient(loss, trainable_vars)

        # Update weights
        self.optimizer.apply_gradients(zip(gradients, trainable_vars))

        # Update the metrics configured in `compile()`.
        self.compiled_metrics.update_state(y, student_predictions)

        # Return a dict of performance
        results = {m.name: m.result() for m in self.metrics}
        results.update(
            {"overall_loss": loss, "student_loss": student_loss,
                "distillation_loss": distillation_loss}
        )
        return results

    def test_step(self, data):
        # Unpack the data
        x, y = data

        # Compute predictions
        y_prediction = self.student(x, training=False)
        teacher_predictions = self.teacher(x, training=False)

        # Calculate the loss
        student_loss = self.student_loss_fn(y, y_prediction)
        distillation_loss = (self.temperature ** 2) * self.distillation_loss_fn(
            tf.nn.softmax(teacher_predictions / self.temperature, axis=1),
            tf.nn.softmax(y_prediction / self.temperature, axis=1),
        )  # cross entropy with the soft targets (logits)
        # weighted average of two different objective functions
        loss = self.alpha * student_loss + (1 - self.alpha) * distillation_loss

        # Update the metrics.
        self.compiled_metrics.update_state(y, y_prediction)

        # Return a dict of performance
        results = {m.name: m.result() for m in self.metrics}
        results.update({"overall_loss": loss, "student_loss": student_loss,
                       "distillation_loss": distillation_loss})
        return results

    def predict(self, data, batch_size):
        logits = self.student.predict(data, batch_size)
        return tf.nn.softmax(logits)

    def save_weights(self, filepath, overwrite=True, save_format=None, options=None):
        self.student.save_weights(
            filepath, overwrite=overwrite, save_format=save_format, options=options)

    def load_weights(self, filepath, by_name=False, skip_mismatch=False, options=None):
        self.student.load_weights(filepath, by_name, skip_mismatch, options)
