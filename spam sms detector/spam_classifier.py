import pandas as pd
import nltk
from nltk.corpus import stopwords
import string
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score

# --- STEP 1: LOAD & CLEAN DATA ---
df = pd.read_csv('spam.csv', encoding='latin-1')
df = df.drop(columns=['Unnamed: 2', 'Unnamed: 3', 'Unnamed: 4'])
df.columns = ['label', 'message']
df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})

# --- STEP 2: ADVANCED TEXT PREPROCESSING ---
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

def advanced_clean(text):
    # 1. Lowercase and remove punctuation
    text = text.lower()
    text = "".join([char for char in text if char not in string.punctuation])
    
    # 2. Tokenize (split into words)
    words = text.split()
    
    # 3. Remove stopwords but KEEP "won", "win", "claim", "cash" (they are vital)
    important_words = {'win', 'won', 'claim', 'cash', 'prize', 'free'}
    clean_words = [w for w in words if w not in stop_words or w in important_words]
    
    return " ".join(clean_words)

# Apply the cleaning to the whole column
df['message_clean'] = df['message'].apply(advanced_clean)

# --- STEP 3: VECTORIZATION (Now with Bigrams) ---
# ngram_range=(1, 2) means look at single words AND pairs of words
tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)
X = tfidf.fit_transform(df['message_clean'])
y = df['label_num']

# --- STEP 4: SPLIT DATA ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- STEP 5: THE FINAL MODEL (Tuned SVM) ---
# C=10 makes the model more aggressive in catching spam
model = SVC(kernel='linear', C=10, class_weight='balanced')
model.fit(X_train, y_train)

# --- STEP 6: PREDICTION FUNCTION ---
def predict_spam(msg):
    cleaned = advanced_clean(msg)
    vectorized = tfidf.transform([cleaned])
    prediction = model.predict(vectorized)
    return "⚠️  SPAM" if prediction[0] == 1 else "✅  HAM (Legit)"

# --- STEP 7: EVALUATION & RESULTS ---
predictions = model.predict(X_test)
print(f"\nFINAL MODEL ACCURACY: {accuracy_score(y_test, predictions) * 100:.2f}%")

print("\n--- NEW TEST RESULTS ---")
msg3 = 'CONGRATULATIONS! You won a 1000 gift card. Click here now!'
print(f"Message 3: {msg3} -> {predict_spam(msg3)}")

msg_bonus = 'Final reminder: you have an outstanding debt of 500. Click the link to pay.'
print(f"Bonus Test: {msg_bonus} -> {predict_spam(msg_bonus)}")
import joblib

# 1. Save the Model
joblib.dump(model, 'spam_model.pkl')

# 2. Save the Vectorizer (the dictionary)
joblib.dump(tfidf, 'tfidf_vectorizer.pkl')

print("\nSuccess! Model and Vectorizer saved as .pkl files.")