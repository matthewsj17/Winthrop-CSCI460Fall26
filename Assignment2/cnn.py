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
    # testRatio is the % of testing data from total
    # valRatio is the % of test data from total, but SKLearn will take this from training, so we calculate actualValRatio
    actualValRatio = valRatio / (1 - testRatio) # this converts it to a 'total' percentage.

    print(f'Test %: {testRatio}, Validation %: {actualValRatio}')
    imagesX = []
    imagesY = []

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

    train_val_X, testX, train_val_Y, testY = train_test_split(imagesX, imagesY, test_size=testRatio, stratify=imagesY, random_state=43)
    trainX, valX, trainY, valY = train_test_split(train_val_X, train_val_Y, test_size=actualValRatio, stratify=train_val_Y, random_state=43)
    return tf.convert_to_tensor(trainX), tf.convert_to_tensor(valX), tf.convert_to_tensor(testX), np.array(trainY, dtype="float32"), np.array(valY, dtype="float32"), np.array(testY, dtype="float32")
    # return tf.convert_to_tensor(imagesX), np.array(imagesY, dtype="float32")


# Load and Preprocess MRI Images
print('Start File')
trX, vlX, ttX, trY, vlY, ttY = gatherImages((PATH), {'yes':1,'no':0}, (imgSize,imgSize))


# Convert Y's to categorical (one-hots) representaiion.
trY = tf.keras.utils.to_categorical(trY)
vlY = tf.keras.utils.to_categorical(vlY)
ttY  = tf.keras.utils.to_categorical(ttY)


print('Build Network')
# Build a Convolutional Neural Network
model = models.Sequential() 

# Convolutional / Pooling Stages
# Layer has 20 filters, each three x three. We use one channel since images are black and white.
model.add(layers.Conv2D(20, (3, 3), activation='relu', input_shape=(imgSize, imgSize, 1)))
model.add(layers.MaxPooling2D((2,2)))
model.add(layers.Conv2D(20, (3, 3), activation='relu', input_shape=(imgSize, imgSize, 1)))
model.add(layers.MaxPooling2D((2,2)))
# Dense Layers
model.add(layers.Flatten())
# 2 Dense Layers of 32 chosen due to loss of converage with 1x64.
model.add(layers.Dense(32, activation='relu'))
model.add(layers.Dense(32, activation='relu'))
model.add(layers.Dense(2, activation='softmax')) # two outputs.

print(model.summary())

# Define our loss function and optimizer, both take from ExampleCode.py
lossFunction = tf.keras.losses.CategoricalCrossentropy()
opt = tf.keras.optimizers.SGD(learning_rate=0.01)


# Train The Model
model.compile(optimizer=opt,
              loss=lossFunction,
              metrics=['accuracy', 'AUC']) # use AUC as well as accuracy for metrics, to see how well the model is fitting ROC.

# Gather our training history of the model.
# We only run 15 epochs since we reach good metrics with it.
trainHistory = model.fit(trX, trY, epochs=15,
                    validation_data=(vlX, vlY)) 



# Evaluate Training/Validation 'Fitness'

trvlX = tf.concat([trX, vlX], axis=0) # combine test and validation data for fitness tests.
trvlY = tf.concat([trY, vlY], axis=0)

fit_loss, fit_auc, fit_acc = model.evaluate(trvlX, trvlY) # evaluate it and...

# Print it
print(f'Training/Validation Loss: {fit_loss}\nTraining/Validation AUC: {fit_auc}\nTraining/Validation Accuracy: {fit_acc}')

fitPred = model.predict(trvlX)
 
# create a confusion matrix of (TP, FP, TN, FN)
cm = tf.math.confusion_matrix(
    labels=np.argmax(trvlY, axis=1),
    predictions=np.argmax(fitPred, axis=1)) #takes the highest value in the predicted probabilty. so [0.7, 0.3] -> [1,0]
print("Training/Validation Confusion Matrix:\n", cm.numpy())

# Evaluate Testing Performance
test_loss, test_auc, test_acc = model.evaluate(ttX, ttY)

print(f'Testing Loss: {test_loss}\nTesting AUC: {test_auc}\nTesting Accuracy: {test_acc}')

testPred = model.predict(ttX)

cm = tf.math.confusion_matrix(
    labels=np.argmax(ttY, axis=1),
    predictions=np.argmax(testPred, axis=1))

print("Testing Confusion Matrix:\n", cm.numpy())


# Testing Classes Individually with Boolean Masking

yesMask = ttY[:,1] == 1
noMask = ttY[:,0] == 1

ttX_yes = tf.boolean_mask(ttX, yesMask)
ttY_yes = ttY[yesMask]     

ttX_no = tf.boolean_mask(ttX, noMask)
ttY_no = ttY[noMask]    

yes2Mask = trvlY[:,1] == 1
no2Mask = trvlY[:,0] == 1

trvlX_yes = tf.boolean_mask(trvlX, yes2Mask)
trvlY_yes = trvlY[yes2Mask]     

trvlX_no = tf.boolean_mask(trvlX, no2Mask)
trvlY_no = trvlY[no2Mask]    




# Evaluate Testing Performance
yes_loss, yes_auc, yes_acc = model.evaluate(ttX_yes, ttY_yes)

print(f' YES CLASS: [Testing Loss: {yes_loss}\nTesting AUC: {yes_auc}\nTesting Accuracy: {yes_acc}]')

# Evaluate Testing Performance
no_loss, no_auc, no_acc = model.evaluate(ttX_no, ttY_no)

print(f' NO CLASS: [Testing Loss: {no_loss}\nTesting AUC: {no_auc}\nTesting Accuracy: {no_acc}]')


# Evaluate Validation/Training Performance
yes2_loss, yes2_auc, yes2_acc = model.evaluate(trvlX_yes, trvlY_yes)

print(f' YES CLASS TV: [ Loss: {yes2_loss}\n AUC: {yes2_auc}\n Accuracy: {yes2_acc}]')

# Evaluate Testing Performance
no2_loss, no2_auc, no2_acc = model.evaluate(trvlX_no, trvlY_no)

print(f' NO CLASS TV:  Loss: {no2_loss}\n AUC: {no2_auc}\n Accuracy: {no2_acc}]')