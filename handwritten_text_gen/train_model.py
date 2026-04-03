import tensorflow as tf
import numpy as np
import os

# 1. Load Data
text = open("dataset.txt", "r", encoding="utf-8").read()

# --- KEY FIX: Define vocab_size here ---
chars = sorted(set(text))
vocab_size = len(chars) 
# ---------------------------------------

char2idx = {u:i for i,u in enumerate(chars)}
idx2char = np.array(chars)
text_as_int = np.array([char2idx[c] for c in text])

# 2. Create Sequences
seq_length = 100 
dataset = tf.data.Dataset.from_tensor_slices(text_as_int)
sequences = dataset.batch(seq_length+1, drop_remainder=True)

def split_input_target(chunk):
    return chunk[:-1], chunk[1:]

dataset = sequences.map(split_input_target).shuffle(10000).batch(64)

# 3. Build a stronger model
model = tf.keras.Sequential([
    # Use the vocab_size we just defined
    tf.keras.layers.Embedding(vocab_size, 256), 
    
    tf.keras.layers.LSTM(512, return_sequences=True), 
    
    tf.keras.layers.Dropout(0.2), 
    
    tf.keras.layers.Dense(vocab_size)
])

model.compile(optimizer='adam', loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True))

# 4. Train
# This will take some time. Watch for the 'loss' to drop below 0.7 for best results.
model.fit(dataset, epochs=50) 

# 5. Save the model
model.save("handwriting_model.keras")
print("Success! Model saved.")