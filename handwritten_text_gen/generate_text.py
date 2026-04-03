import tensorflow as tf
import numpy as np

# 1. Load the model and dataset info
# Ensure "handwriting_model.keras" and "dataset.txt" are in your current folder
model = tf.keras.models.load_model("handwriting_model.keras")
text = open("dataset.txt", "r", encoding="utf-8").read()

# 2. Rebuild the vocabulary mappings
chars = sorted(set(text))
char2idx = {u:i for i,u in enumerate(chars)}
idx2char = np.array(chars)

def generate_text(start_string, length=400, temperature=0.5):
    # Convert start string to numbers
    input_indices = [char2idx[s] for s in start_string]
    input_indices = tf.expand_dims(input_indices, 0)

    generated_text = []

    for i in range(length):
        predictions = model(input_indices)
        predictions = predictions[:, -1, :] 
        
        # Apply temperature (Lower means more confident/stable)
        predictions = predictions / temperature
        
        # --- GREEDY SAMPLING (k=1) ---
        # This removes the randomness that causes typos like "connecstare"
        # It forces the model to pick its BEST guess every time.
        values, indices = tf.math.top_k(predictions, k=2)
        predicted_id = indices[0, 0].numpy()

        # Update input with sliding window (remembers the last 100 chars)
        input_indices = tf.concat([input_indices, [[predicted_id]]], axis=-1)
        input_indices = input_indices[:, -100:] 

        generated_text.append(idx2char[predicted_id])

    # Return the string so the print statement can display it
    return start_string + "".join(generated_text)

# --- EXECUTION ---
# Use a prompt that exists in your dataset for the best starting "rhythm"
seed_text = "artificial intelligence is a powerful tool "

print("\n--- GENERATED HANDWRITTEN-STYLE TEXT ---")
# Calling the function with k=1 logic inside
output = generate_text(seed_text, length=500, temperature=0.5)

print(output)
print("\n-----------------------------------------")