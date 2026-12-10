# Imports / Prerequisites


import os, sys
from sklearn.model_selection import train_test_split
import numpy as np

import tensorflow as tf 
from tensorflow.keras import datasets, layers, models
import matplotlib.pyplot as plt

PATH = '/data/csci460/BTD'
imgSize = 224

def gatherImages(basedir, classDict, imageSize=None, testRatio=0.2, valRatio=0.1):
    imagesX = []
    imagesY = []
    # imagesC = [] # images class, yes or no!

    for classKey in classDict:
        dirName = os.path.join(basedir, classKey)
        for filename in os.listdir(dirName):
            # Filename name is class (y or n) and number.
            fn = os.path.join(dirName, filename)

            # if(quiet != True):
            #     print(fn) # print image name. 

            rawImage = tf.keras.preprocessing.image.load_img(fn, target_size=imageSize, color_mode='grayscale')
            image = tf.keras.preprocessing.image.img_to_array(rawImage)/255.0

            # Add 1 entry to image tensor  and class vector
            imagesX.append(image)
            imagesY.append(classDict[classKey])

    train_val_X, testX, train_val_Y, testY = train_test_split(imagesX, imagesY, test_size=testRatio)
    trainX, valX, trainY, valY = train_test_split(train_val_X, train_val_Y, test_size=valRatio)
    return tf.convert_to_tensor(trainX), tf.convert_to_tensor(valX), tf.convert_to_tensor(testX), np.array(trainY, dtype="float32"), np.array(valY, dtype="float32"), np.array(testY, dtype="float32")
    #return tf.convert_to_tensor(imagesX), np.array(imagesY, dtype="float32")


# Load and Preprocess MRI Images
print('Start File')
trX, vlX, ttX, trY, vlY, ttY = gatherImages((PATH), {'yes':1,'no':0}, (224,224))

# print(trX)

# Convert Y's to categorical (one-hots) representaiion.
trY = tf.keras.utils.to_categorical(trY)
vlY = tf.keras.utils.to_categorical(vlY)
ttY  = tf.keras.utils.to_categorical(ttY)


print('Build Network')
# Build a Convolutional Neural Network
model = models.Sequential() 

# Convolutional / Pooling Stages
model.add(layers.Conv2D(50, (3, 3), activation='relu', input_shape=(imgSize, imgSize, 1)))
model.add(layers.MaxPooling2D((2,2)))

# Dense Layers
model.add(layers.Flatten())
model.add(layers.Dense(64, activation='relu'))
model.add(layers.Dense(2, activation='softmax')) # two outputs.

print(model.summary())


lossFunction = tf.keras.losses.CategoricalCrossentropy()
opt = tf.keras.optimizers.SGD(learning_rate=0.01)


# Train The Model
model.compile(optimizer=opt,
              loss=lossFunction,
              metrics=['accuracy'])

trainHistory = model.fit(trX, trY, epochs=10,
                    validation_data=(vlX, vlY))


# Evaluate Performance
model.evaluate(ttX, ttY)

