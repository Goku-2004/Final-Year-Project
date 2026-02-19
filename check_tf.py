
print("Importing tensorflow...")
import tensorflow as tf
print(f"TensorFlow version: {tf.__version__}")
print("Creating a simple tensor...")
x = tf.constant([[1., 2., 3.]])
print(x)
print("Done.")
