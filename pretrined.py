

import  tensorflow_datasets as tfds
import  tensorflow as tf
import keras
import numpy as np
dataset ,info = tfds.load("tf_flowers",as_supervised=True,with_info=True)
dataset_size = info.splits["train"].num_examples
class_names = info.features["label"].names
n_classes = info.features["label"].num_classes


test_set , validation_set,train_set = tfds.load(
    "tf_flowers", split= ["train[:10%]", "train[10%:25%]","train[25%:]"],
    as_supervised= True
)


def preprocessing(image,label):
    resize_image=tf.image.resize(image,[224,224])
    final_image=keras.applications.xception.preprocess_input(resize_image)
    return final_image,label


batch_size = 32
train_set = train_set.shuffle(1000)
train_set = train_set.map(preprocessing).batch(batch_size).prefetch(1)
validation_set = validation_set.map(preprocessing).batch(batch_size).prefetch(1)
test_set = test_set.map(preprocessing).batch(batch_size).prefetch(1)


base_model = tf.keras.applications.xception.Xception(weights="imagenet",include_top=False)
avg=keras.layers.GlobalAveragePooling2D()(base_model.output)
class_outputs=keras.layers.Dense(n_classes,activation="softmax")(avg)
loc_output=keras.layers.Dense(4)(avg)
model = keras.models.Model(inputs=base_model.input, outputs=[class_outputs,loc_output])

for layer in base_model.layers:
    layer.trainable = False

optimizer = keras.optimizers.SGD(learning_rate=0.2,momentum=0.9,decay=0.01)
model.compile(optimizer=optimizer,loss=["sparse_categorical_crossentropy","mse"],loss_weights=[0.8,0.2],metrics=["accuracy"])
history = model.fit(train_set , epochs=5,validation_data=validation_set)