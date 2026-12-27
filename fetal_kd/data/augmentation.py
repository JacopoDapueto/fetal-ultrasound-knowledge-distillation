import math

import tensorflow as tf
import tensorflow_addons as tfa


def _do_nothing(image):
    return image


def _random_true_false():
    prob = tf.random.uniform(shape=[], minval=0., maxval=1., dtype=tf.float32)
    predicate = tf.less(prob, 0.5)
    return predicate


def _image_and_label_flip_up_down(image):
    image_flip = tf.image.flip_up_down(image)
    return image_flip


def _image_and_label_flip_left_right(image):
    image_flip = tf.image.flip_left_right(image)
    return image_flip


def _image_random_flip_left_right(image):
    predicate = _random_true_false()
    image_aug = tf.cond(predicate, lambda: _image_and_label_flip_left_right(image),
                        lambda: _do_nothing(image))
    return image_aug


def _image_random_flip_up_down(image):
    predicate = _random_true_false()
    image_aug = tf.cond(predicate, lambda: _image_and_label_flip_up_down(image),
                        lambda: _do_nothing(image))
    return image_aug


def us_classification_augmentation(image, label, image_name=None):
    image_side = tf.shape(image)[1]
    img = _image_random_flip_left_right(image)
    img = _image_random_flip_up_down(img)
    gamma = tf.random.uniform((1,), 0.3, 1.7)
    img = tf.math.pow(img, gamma)
    img /= tf.math.reduce_max(img)
    size_r = int(tf.random.uniform([1], 0.8, 1.2)[0] *tf.cast(image_side, dtype=tf.float32))
    angle_r = (tf.random.uniform([1])[0] * 20 - 10) * math.pi / 180
    img = tf.image.resize(img, (size_r, size_r))
    img = tf.image.resize_with_crop_or_pad(img, image_side, image_side)
    img = tfa.image.rotate(img, angle_r, interpolation='BILINEAR')
    if image_name is None:
        return img, label
    else:
        return img, label, image_name
