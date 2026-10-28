
from pathlib import Path
import json
import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2,
    preprocess_input,
)
from tensorflow.keras import layers, models

# =========================
# 1. PENGATURAN
# =========================

DATASET_DIR = Path("Dataset/raw")
MODEL_DIR = Path("Models")
MODEL_PATH = MODEL_DIR / "fruit_quality.keras"

CLASS_NAMES = ["bad", "good", "medium"]
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 10
SEED = 42

MODEL_DIR.mkdir(parents=True, exist_ok=True)

tf.keras.utils.set_random_seed(SEED)

# =========================
# 2. MEMBACA DATASET
# =========================

image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

image_paths = []
labels = []

if not DATASET_DIR.exists():
    raise FileNotFoundError(
        f"Folder dataset tidak ditemukan: {DATASET_DIR.resolve()}"
    )

fruit_folders = [
    folder for folder in DATASET_DIR.iterdir()
    if folder.is_dir()
]

if not fruit_folders:
    raise ValueError("Tidak ditemukan folder jenis buah di dataset.")

print("Jenis buah yang ditemukan:")

for fruit_folder in sorted(fruit_folders):
    print(f"- {fruit_folder.name}")

    for class_name in CLASS_NAMES:
        class_folder = fruit_folder / class_name

        if not class_folder.is_dir():
            print(f"  PERINGATAN: folder {class_folder} tidak ditemukan")
            continue

        files = [
            file for file in class_folder.rglob("*")
            if file.is_file()
            and file.suffix.lower() in image_extensions
        ]

        print(f"  {class_name}: {len(files)} gambar")

        for file in files:
            image_paths.append(str(file))
            labels.append(CLASS_NAMES.index(class_name))

if not image_paths:
    raise ValueError(
        "Tidak ada gambar yang ditemukan. Periksa struktur dataset."
    )

image_paths = np.array(image_paths)
labels = np.array(labels)

print("\nTotal gambar:", len(image_paths))

for index, class_name in enumerate(CLASS_NAMES):
    print(f"Total {class_name}: {np.sum(labels == index)}")

# Pastikan setiap kelas memiliki cukup gambar
for index, class_name in enumerate(CLASS_NAMES):
    if np.sum(labels == index) < 3:
        raise ValueError(
            f"Kelas {class_name} memiliki kurang dari 3 gambar."
        )

# =========================
# 3. MEMBAGI DATASET
# =========================

train_paths, temp_paths, train_labels, temp_labels = (
    train_test_split(
        image_paths,
        labels,
        test_size=0.30,
        random_state=SEED,
        stratify=labels,
    )
)

val_paths, test_paths, val_labels, test_labels = (
    train_test_split(
        temp_paths,
        temp_labels,
        test_size=0.50,
        random_state=SEED,
        stratify=temp_labels,
    )
)

print("\nPembagian dataset:")
print("Training   :", len(train_paths))
print("Validasi   :", len(val_paths))
print("Pengujian  :", len(test_paths))

# =========================
# 4. MEMUAT DAN MEMPROSES GAMBAR
# =========================

def load_image(path, label):
    image = tf.io.read_file(path)
    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False,
    )
    image.set_shape([None, None, 3])

    image = tf.image.resize(image, IMAGE_SIZE)
    image = preprocess_input(image)

    return image, label


def make_dataset(paths, labels, training=False):
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

    if training:
        dataset = dataset.shuffle(
            buffer_size=len(paths),
            seed=SEED,
        )

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


train_ds = make_dataset(train_paths, train_labels, training=True)
val_ds = make_dataset(val_paths, val_labels)
test_ds = make_dataset(test_paths, test_labels)

# =========================
# 5. MEMBANGUN MODEL
# =========================

data_augmentation = models.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.08),
])

base_model = MobileNetV2(
    input_shape=(*IMAGE_SIZE, 3),
    include_top=False,
    weights="imagenet",
)

base_model.trainable = False

inputs = layers.Input(shape=(*IMAGE_SIZE, 3))
x = data_augmentation(inputs)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.25)(x)
outputs = layers.Dense(
    len(CLASS_NAMES),
    activation="softmax",
)(x)

model = models.Model(inputs, outputs)

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()

# =========================
# 6. MELATIH MODEL
# =========================

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(MODEL_PATH),
        monitor="val_loss",
        save_best_only=True,
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
    ),
]

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
)


# =========================
# 6B. FINE-TUNING MOBILENETV2
# =========================

print("\nMemulai fine-tuning...")

# Buka lapisan dasar MobileNetV2
base_model.trainable = True

# Bekukan semua lapisan kecuali 30 lapisan terakhir
for layer in base_model.layers[:-30]:
    layer.trainable = False

# Batch Normalization tetap dibekukan agar training lebih stabil
for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

# Wajib compile ulang setelah mengubah trainable layers
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

fine_tune_callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(MODEL_PATH),
        monitor="val_loss",
        save_best_only=True,
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
    ),
]

fine_tune_history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10,
    callbacks=fine_tune_callbacks,
)

print("\nFine-tuning selesai.")

# =========================
# 7. MENGUJI MODEL
# =========================

model = tf.keras.models.load_model(MODEL_PATH)

test_loss, test_accuracy = model.evaluate(test_ds)

print(f"\nTest loss     : {test_loss:.4f}")
print(f"Test accuracy : {test_accuracy:.2%}")

probabilities = model.predict(test_ds)
predicted_labels = np.argmax(probabilities, axis=1)

print("\nClassification report:")
print(
    classification_report(
        test_labels,
        predicted_labels,
        labels=[0, 1, 2],
        target_names=CLASS_NAMES,
        zero_division=0,
    )
)

print("Confusion matrix:")
print(
    confusion_matrix(
        test_labels,
        predicted_labels,
        labels=[0, 1, 2],
    )
)

# =========================
# 8. MENYIMPAN LABEL
# =========================

with open(MODEL_DIR / "class_names.json", "w") as file:
    json.dump(CLASS_NAMES, file, indent=4)

print(f"\nModel tersimpan di: {MODEL_PATH.resolve()}")
print("Label tersimpan di: Models/class_names.json")
