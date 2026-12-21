import numpy as np
import matplotlib.pyplot as plt
from keras import layers, models, utils
from sklearn.model_selection import train_test_split
import os
import gzip
import struct
import zipfile


# Lettore del dataset EMNIST.
# Il pacchetto `emnist` scarica correttamente il dataset, ma la sua funzione di parsing
# non è compatibile con le versioni recenti di NumPy: qui leggiamo direttamente lo zip in cache.
def _emnist_zip_path():
    try:
        import emnist
        if hasattr(emnist, "ensure_cached_data"):
            emnist.ensure_cached_data()  # Scarica il dataset se non è già presente
        if hasattr(emnist, "get_cached_data_path"):
            return emnist.get_cached_data_path()
    except ImportError:
        pass
    return os.path.join(os.path.expanduser("~"), ".cache", "emnist", "emnist.zip")


def _parse_idx(data):
    # Formato IDX: 2 byte a zero, 1 byte tipo dati, 1 byte numero dimensioni,
    # poi le dimensioni come interi big-endian a 32 bit, poi i dati (uint8).
    ndim = data[3]
    dims = struct.unpack(">" + "I" * ndim, data[4:4 + 4 * ndim])
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * ndim).reshape(dims)


def _extract(dataset, usage, component):
    n = 3 if component == "images" else 1
    target = f"emnist-{dataset}-{usage}-{component}-idx{n}-ubyte"
    with zipfile.ZipFile(_emnist_zip_path()) as zf:
        name = next(m for m in zf.namelist() if m.endswith(target + ".gz") or m.endswith(target))
        data = zf.read(name)
    if name.endswith(".gz"):
        data = gzip.decompress(data)
    return _parse_idx(data)


def extract_training_samples(dataset):
    return _extract(dataset, "train", "images"), _extract(dataset, "train", "labels")


def extract_test_samples(dataset):
    return _extract(dataset, "test", "images"), _extract(dataset, "test", "labels")


# Mappo le lettere C, D, F, S, V, X ai rispettivi indici
selected_labels = [3, 4, 6, 19, 22, 24]

# Carico i campioni di allenamento dal dataset EMNIST (letters)
x_train, y_train = extract_training_samples('letters') # Dati di allenamento
x_temp, y_temp = extract_test_samples('letters')  # Dati di test temporanei


# Filtro i campioni corrispondenti alle lettere selezionate
train_mask = np.isin(y_train, selected_labels) # Maschera per i dati di allenamento
temp_mask = np.isin(y_temp, selected_labels) # Maschera 
x_train, y_train = x_train[train_mask], y_train[train_mask] # Applico il filtro ai dati di allenamento
x_temp, y_temp = x_temp[temp_mask], y_temp[temp_mask] # Applica il filtro ai dati di test

# Normalizzo i pixel delle immagini in un intervallo [0, 1]
x_train = x_train/255
x_temp = x_temp/255

# Ridimensiono le immagini in un formato adatto alla rete convoluzionale (28x28 con 1 canale)
x_train = np.array(x_train).reshape(-1, 28, 28, 1)
x_temp =  np.array(x_temp).reshape(-1, 28, 28, 1)

# Rimappo le etichette da 0 a 5
y_train = np.array([selected_labels.index(label) for label in y_train])
y_temp = np.array([selected_labels.index(label) for label in y_temp])

# Converto le etichette in un formato "one-hot encoding" necessario per la classificazione
y_train = utils.to_categorical(y_train, num_classes = len(selected_labels))
y_temp = utils.to_categorical(y_temp, num_classes = len(selected_labels))

# Suddivido i dati temporanei in set di validazione e di test
x_validation, x_test, y_validation, y_test = train_test_split(x_temp, y_temp, test_size=0.5, random_state=42)


# Funzione per eseguire data augmentation sui campioni della lettera "C"
def augment_letter_c(x_train, y_train, selected_labels, label_to_augment = 3, augment_factor = 1):
    label_index = selected_labels.index(label_to_augment)

    # Filtra i campioni di training della lettera 'C'
    c_indices = np.where(np.argmax(y_train, axis=1) == label_index)[0]
    c_images = x_train[c_indices]

    # Definisce una pipeline di augmentation con i layer di preprocessing di Keras 3
    # (sostituisce ImageDataGenerator di keras_preprocessing, deprecato)
    augmenter = models.Sequential([
        layers.RandomRotation(15 / 360),        # Rotazione casuale fino a 15 gradi
        layers.RandomTranslation(0.1, 0.1),     # Traslazione verticale/orizzontale fino al 10%
        layers.RandomZoom(0.1),                 # Zoom fino al 10%
    ])

    # Genera augment_factor nuovi campioni per ogni immagine originale
    c_images = c_images.reshape((-1, 28, 28, 1)).astype("float32")
    augmented_images = np.concatenate(
        [np.asarray(augmenter(c_images, training=True)) for _ in range(augment_factor)], axis=0
    )
    augmented_labels = [label_index] * len(augmented_images)

    # Converte le etichette e aggiunge i nuovi campioni al dataset di training
    augmented_labels = utils.to_categorical(augmented_labels, num_classes = len(selected_labels))

    x_train_augmented = np.concatenate([x_train, augmented_images], axis=0)
    y_train_augmented = np.concatenate([y_train, augmented_labels], axis=0)

    return x_train_augmented, y_train_augmented

# Applico la data augmentation per la lettera "C"
x_train_augmented, y_train_augmented = augment_letter_c(x_train, y_train, selected_labels)


# Creo il modello della rete neurale
model = models.Sequential(
    [
        layers.Input(shape=(28, 28, 1)),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),  # Dropout per ridurre overfitting
        layers.Dense(len(selected_labels), activation="softmax"),
    ]
)

# Compilazione del modello
model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

# Addestramento del modello
history = model.fit(x_train_augmented, y_train_augmented, epochs=10, batch_size = 64, verbose = 1, validation_data=(x_validation, y_validation))


# Valutazione del modello sui dati di test
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"Accuratezza sui dati di test: {test_acc * 100:.2f}%")
print(f"Loss sui dati di test: {test_loss:.4f}")


# Visualizzazione risultati di Accuracy
plt.plot(history.history['accuracy'], label="Accuratezza training")
plt.plot(history.history['val_accuracy'], label = "Accuratezza validation")
plt.axhline(y=test_acc, color="green", linestyle = "--", label = f"Test accuracy: {test_acc * 100:.2f}%")
plt.title('Accuratezza del modello durante l\'addestramento')
plt.xlabel('Epochs')
plt.ylabel('accuracy')
plt.legend()
plt.show()

# Visualizzazione risultati di loss
plt.plot(history.history['loss'], label="Loss training")
plt.plot(history.history['val_loss'], label = "loss validation")
plt.axhline(y=test_loss, color="green", linestyle = "--", label = f"Test loss: {test_loss:.4f}")
plt.title('Loss del modello durante l\'addestramento')
plt.xlabel('Epochs')
plt.ylabel('loss')
plt.legend()
plt.show()

model.save("models/smart_vacuum.keras")  # il modello caricato da smart_vacuum
