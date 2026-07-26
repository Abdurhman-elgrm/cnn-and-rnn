from sklearn.datasets import load_sample_image
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow import keras

# china = load_sample_image('china.jpg')/255
# flower = load_sample_image('flower.jpg')/255
#
# images =np.array([china, flower])
#
# batch_size, height, width, channels = images.shape
#
#
# filter=np.zeros(shape=(7,7,channels,2) ,dtype=np.float32)
#
# filter[:,3,:,0]=1
# filter[3,:,:,1]=1
#
# conv = keras.layers.Conv2D(filter=32, kernel_size=3,strides=1, padding='same', activation='relu')
#
# max_pool = keras.layers.MaxPool2D(pool_size=2)
# output= tf.nn.max_pool(images, ksize=(1,1,1,3) , strides=(1, 1, 1, 1), padding='VALID')
#
#
# outputs=tf.nn.conv2d(images,filter,strides=1,padding='SAME')
# plt.imshow(outputs[0,:,:,0],cmap='gray')
# plt.show()

model = keras.models.Sequential([
    keras.layers.Conv2D(64,7,activation="relu",padding="same", input_shape=[28,28,1]),
    keras.layers.MaxPool2D(2),
    keras.layers.Conv2D(128,3,activation="relu",padding="same"),
    keras.layers.Conv2D(128,3,activation="relu",padding="same"),
    keras.layers.MaxPool2D(2),
    keras.layers.Conv2D(256,3,activation="relu",padding="same"),
    keras.layers.Conv2D(256,3,activation="relu",padding="same"),
    keras.layers.MaxPool2D(2),
    keras.layers.Flatten(),
    keras.layers.Dense(128,activation="relu"),
    keras.layers.Dropout(0.5),
    keras.layers.Dense(64,activation="relu"),
    keras.layers.Dropout(0.5),
    keras.layers.Dense(10,activation="softmax")
])


