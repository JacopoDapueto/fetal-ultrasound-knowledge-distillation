import tensorflow as tf
import tensorflow_addons as tfa


# optimizer of the teachers: learning rate and weight decay decrease exponentially
def get_teacher_optimizer(lr=1e-4, wd=5e-5, decay_steps=100, decay_rate=0.9):

    # prepare optimizer with weight decay
    lr_schedule = tf.optimizers.schedules.ExponentialDecay(
        lr, decay_steps, decay_rate)
    wd_schedule = tf.optimizers.schedules.ExponentialDecay(
        wd, decay_steps, decay_rate)
    optimizer = tfa.optimizers.AdamW(
        learning_rate=lr_schedule, weight_decay=lambda: None)
    optimizer.weight_decay = lambda: wd_schedule(optimizer.iterations)

    return optimizer
