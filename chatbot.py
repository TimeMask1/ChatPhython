import random
import json
import pickle
import numpy as np
import os

import nltk
from nltk.stem import WordNetLemmatizer

from tensorflow.keras.models import load_model

lemmatizer = WordNetLemmatizer()

# Ruta de archivos
base_dir = os.path.join(os.path.expanduser("~"), "chatbot_files")

# Cargar datos
with open("intents.json", encoding='utf-8') as file:
    intents = json.load(file)

words = pickle.load(open(os.path.join(base_dir, 'words.pkl'), 'rb'))
classes = pickle.load(open(os.path.join(base_dir, 'classes.pkl'), 'rb'))
model = load_model(os.path.join(base_dir, 'chatbot_model.keras'))

# NLTK (solo si no está instalado)
try:
    nltk.data.find('tokenizers/punkt')
except:
    nltk.download('punkt')

try:
    nltk.data.find('tokenizers/punkt_tab')
except:
    nltk.download('punkt_tab')

# ----------------------------
# FUNCIONES DEL MODELO
# ----------------------------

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
    return "No entendí eso, intenta de otra forma."

# ----------------------------
# CHATBOT LOCAL
# ----------------------------

def respuesta(message):
    tag, prob = predict_class(message)

    # Si la probabilidad es baja, dar respuesta genérica
    if prob < 0.7:
        return "No estoy seguro de entenderte, intenta decirlo diferente."

    return get_response(tag)
# ----------------------------
# LOOP
# ----------------------------

print("Chatbot local listo (escribe 'salir')\n")

while True:
    msg = input("Tú: ")

    if msg.lower() == "salir":
        break

    print("Bot:", respuesta(msg))