import random
import json
import pickle
import numpy as np
import os

import nltk
from nltk.stem import WordNetLemmatizer

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import SGD
from tensorflow.keras.callbacks import EarlyStopping  # Mejora: detener entrenamiento automáticamente

lemmatizer = WordNetLemmatizer()

# Ruta segura en el sistema (evita errores de permisos o rutas incorrectas)
base_dir = os.path.join(os.path.expanduser("~"), "chatbot_files")
os.makedirs(base_dir, exist_ok=True)

print("Carpeta de trabajo:", base_dir)

# Ruta del archivo intents.json (se toma desde el mismo directorio del script)
intents_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'intents.json')

if not os.path.exists(intents_path):
    raise FileNotFoundError(f"No se encontró intents.json en: {intents_path}")

with open(intents_path, encoding='utf-8') as file:
    intents = json.load(file)

# Descarga de recursos NLTK solo si no existen (evita descargas repetidas)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

try:
    nltk.data.find('corpora/omw-1.4')
except LookupError:
    nltk.download('omw-1.4')

words = []
classes = []
documents = []
ignore_letters = ['?', '!', '¿', '.', ',']

# Procesamiento de los patrones del archivo intents
for intent in intents['intents']:
    for pattern in intent['patterns']:
        try:
            word_list = nltk.word_tokenize(pattern)
        except:
            # Fallback en caso de error de tokenización
            word_list = pattern.split()

        words.extend(word_list)
        documents.append((word_list, intent["tag"]))

        if intent["tag"] not in classes:
            classes.append(intent["tag"])

# Validación: asegurar que hay datos para entrenar
if not documents:
    raise ValueError("No hay datos para entrenar. Revisa intents.json")

# Normalización de palabras (minúsculas + lematización + filtrado)
words = [
    lemmatizer.lemmatize(word.lower())
    for word in words
    if word not in ignore_letters
]

words = sorted(set(words))

# Función para guardar archivos de forma segura
def save_file(data, filename):
    path = os.path.join(base_dir, filename)
    with open(path, 'wb') as f:
        pickle.dump(data, f)
    print(f"Guardado en: {path}")

# Guardar vocabulario y clases
save_file(words, 'words.pkl')
save_file(classes, 'classes.pkl')

# Preparación del entrenamiento
training = []
output_empty = [0] * len(classes)

for document in documents:
    bag = []

    # Normalización consistente en patrones
    word_patterns = [
        lemmatizer.lemmatize(word.lower())
        for word in document[0]
        if word not in ignore_letters
    ]

    # Bag of Words
    for word in words:
        bag.append(1 if word in word_patterns else 0)

    # One-hot encoding de la salida
    output_row = output_empty[:]
    output_row[classes.index(document[1])] = 1

    training.append([bag, output_row])

# Mezclar datos para evitar sesgo
random.shuffle(training)

# Separar entradas y salidas
train_x = np.array([i[0] for i in training])
train_y = np.array([i[1] for i in training])

# Validación de datos
if len(train_x) == 0:
    raise ValueError("train_x está vacío, no se puede entrenar el modelo")

# Información útil para depuración
print("Palabras únicas:", len(words))
print("Clases:", len(classes))
print("Ejemplos de entrenamiento:", len(training))

# Definición del modelo
model = Sequential([
    Dense(128, input_shape=(len(train_x[0]),), activation='relu'),
    Dropout(0.5),
    Dense(64, activation='relu'),
    Dropout(0.5),
    Dense(len(train_y[0]), activation='softmax')
])

# Configuración del optimizador
sgd = SGD(learning_rate=0.001, momentum=0.9, nesterov=True)

model.compile(
    loss='categorical_crossentropy',
    optimizer=sgd,
    metrics=['accuracy']
)

# Early stopping: detiene el entrenamiento si ya no mejora
early_stop = EarlyStopping(monitor='loss', patience=10)

# Entrenamiento del modelo
model.fit(
    train_x,
    train_y,
    epochs=100,
    batch_size=5,
    verbose=1,
    callbacks=[early_stop]
)

# Guardar modelo entrenado
model_path = os.path.join(base_dir, "chatbot_model.keras")
model.save(model_path)

print(f"Modelo guardado en: {model_path}")