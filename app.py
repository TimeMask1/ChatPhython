from flask import Flask, render_template, request, jsonify
import random
import json
import pickle
import numpy as np
import os

import nltk
from nltk.stem import WordNetLemmatizer
from tensorflow.keras.models import load_model

from openai import OpenAI

app = Flask(__name__)

lemmatizer = WordNetLemmatizer()

#  Cliente GPT (usa variable de entorno)
client = OpenAI()

# Ruta archivos
base_dir = os.path.join(os.path.expanduser("~"), "chatbot_files")

# Cargar modelo local
model = load_model(os.path.join(base_dir, "chatbot_model.keras"))
words = pickle.load(open(os.path.join(base_dir, "words.pkl"), 'rb'))
classes = pickle.load(open(os.path.join(base_dir, "classes.pkl"), 'rb'))

with open("intents.json", encoding='utf-8') as file:
    intents = json.load(file)

nltk.download('punkt')
nltk.download('punkt_tab')

# -------------------------
# FUNCIONES LOCALES
# -------------------------

def clean_up_sentence(sentence):
    try:
        sentence_words = nltk.word_tokenize(sentence)
    except:
        sentence_words = sentence.split()

    return [lemmatizer.lemmatize(word.lower()) for word in sentence_words]

def bag_of_words(sentence):
    sentence_words = clean_up_sentence(sentence)
    bag = [0]*len(words)

    for w in sentence_words:
        for i, word in enumerate(words):
            if word == w:
                bag[i] = 1

    return np.array(bag)

def predict_class(sentence):
    bow = bag_of_words(sentence)
    res = model.predict(np.array([bow]), verbose=0)[0]

    max_prob = np.max(res)
    max_index = np.argmax(res)

    return classes[max_index], max_prob

def get_response(tag):
    for i in intents['intents']:
        if i["tag"] == tag:
            return random.choice(i['responses'])
    return None

# -------------------------
# GPT
# -------------------------

def gpt_response(message):
    response = client.chat.completions.create(
        model="gpt-5-mini",
        messages=[
            {"role": "system", "content": "Eres un asistente útil, claro y breve."},
            {"role": "user", "content": message}
        ]
    )
    return response.choices[0].message.content

# -------------------------
# RUTA CHAT
# -------------------------

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    message = request.json["message"]

    tag, prob = predict_class(message)

    # LÓGICA HÍBRIDA
    if prob < 0.7:
        response = gpt_response(message)
    else:
        response = get_response(tag)
        if not response:
            response = gpt_response(message)

    return jsonify({"response": response})

# -------------------------

if __name__ == "__main__":
    app.run(debug=True)