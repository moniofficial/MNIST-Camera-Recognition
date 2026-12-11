import tensorflow as tf
import numpy as np
tf.keras.utils.set_random_seed(42)
(x,y),(xt,yt)=tf.keras.datasets.mnist.load_data()
model=tf.keras.Sequential([tf.keras.Input((784,)),tf.keras.layers.Dense(128,activation='relu'),tf.keras.layers.Dense(10)])
model.compile(optimizer='adam',loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),metrics=['accuracy'])
model.fit(x.reshape(-1,784)/255.,y,epochs=8,batch_size=128,validation_split=.1)
print('MNIST test:',model.evaluate(xt.reshape(-1,784)/255.,yt))
w1,b1,w2,b2=model.get_weights();np.savez('weights.npz',w1=w1,b1=b1,w2=w2,b2=b2)
