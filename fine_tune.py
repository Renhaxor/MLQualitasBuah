
from pathlib import Path
import json
import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# =========================
# 1. PENGATURAN
# =========================

DATASET_DIR = Path("Dataset/raw")
MODEL_DIR = Path("Models")

OLD_MODEL_PATH = MODEL_DIR / "fruit_quality.keras"
LABEL_PATH = MODEL_DIR / "class_names.json"
NEW_MODEL_PATH = MODEL_DIR / "fruit_quality_finetuned.keras"

CLASS_NAMES = ["bad", "good", "medium"]
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 10
SEED = 42

tf.keras.utils.set_random_seed(SEED)

if not OLD_MODEL_PATH.exists():
    raise FileNotFoundError(f"Model lama tidak ditemukan: {OLD_MODEL_PATH}")

if not LABEL_PATH.exists():
    raise FileNotFoundError(f"File label tidak ditemukan: {LABEL_PATH}")

with open(LABEL_PATH, "r", encoding="utf-8") as f:
    saved_classes = json.load(f)

if saved_classes != CLASS_NAMES:
    raise ValueError(
        f"Urutan label berbeda! Label tersimpan: {saved_classes}"
    )

# =========================
# 2. MEMBACA DATASET
# =========================

extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
image_paths = []
labels = []

for fruit_folder in sorted(DATASET_DIR.iterdir()):
    if not fruit_folder.is_dir():
        continue

    for class_name in CLASS_NAMES:
        class_folder = fruit_folder / class_name

        if not class_folder.exists():
            continue

        for file in class_folder.rglob("*"):
            if file.is_file() and file.suffix.lower() in extensions:
                image_paths.append(str(file))
                labels.append(CLASS_NAMES.index(class_name))

if not image_paths:
    raise ValueError("Tidak ada gambar. Periksa folder Dataset/raw.")

image_paths = np.array(image_paths)
labels = np.array(labels)

for index, class_name in enumerate(CLASS_NAMES):
    count = int(np.sum(labels == index))
    print(f"{class_name}: {count} gambar")

    if count < 3:
        raise ValueError(f"Gambar kelas {class_name} kurang dari 3.")

print("Total gambar:", len(image_paths))

# Pembagian dibuat sama seperti train.py sebelumnya.
train_paths, temp_paths, train_labels, temp_labels = train_test_split(
    image_paths,
    labels,
    test_size=0.30,
    random_state=SEED,
    stratify=labels,
)

val_paths, test_paths, val_labels, test_labels = train_test_split(
    temp_paths,
    temp_labels,
    test_size=0.50,
    random_state=SEED,
    stratify=temp_labels,
)

print("Training:", len(train_paths))
print("Validasi:", len(val_paths))
print("Pengujian:", len(test_paths))

# =========================
# 3. MEMPROSES GAMBAR
# =========================

def load_image(path, label):
    image = tf.io.read_file(path)
    image = tf.io.decode_image(
        image, channels=3, expand_animations=False
    )
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMAGE_SIZE)
    image = preprocess_input(image)
    return image, label


def make_dataset(paths, targets, training=False):
    ds = tf.data.Dataset.from_tensor_slices((paths, targets))

    if training:
        ds = ds.shuffle(
            buffer_size=len(paths),
            seed=SEED,
            reshuffle_each_iteration=True,
        )

    ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH_SIZE)
    return ds.prefetch(tf.data.AUTOTUNE)


train_ds = make_dataset(train_paths, train_labels, training=True)
val_ds = make_dataset(val_paths, val_labels)
test_ds = make_dataset(test_paths, test_labels)

# =========================
# 4. MEMUAT MODEL LAMA
# =========================

print("\nMemuat model lama...")
model = tf.keras.models.load_model(OLD_MODEL_PATH)

print("Model lama berhasil dimuat.")
print("Output model:", model.output_shape)

if model.output_shape[-1] != len(CLASS_NAMES):
    raise ValueError("Jumlah output model tidak sesuai dengan jumlah kelas.")

# Cari MobileNetV2 di dalam model yang tersimpan.
base_model = next(
    (
        layer for layer in model.layers
        if isinstance(layer, tf.keras.Model)
        and "mobilenetv2" in layer.name.lower()
    ),
    None,
)

if base_model is None:
    raise ValueError(
        "Lapisan MobileNetV2 tidak ditemukan sebagai model di dalam "
        "model tersimpan. Periksa model.summary() sebelum melanjutkan."
    )

# =========================
# 5. FINE-TUNING
# =========================

print("\nMengatur fine-tuning...")
base_model.trainable = True

# Bekukan semua lapisan kecuali 30 lapisan terakhir.
for layer in base_model.layers[:-30]:
    layer.trainable = False

# Batch Normalization tetap dibekukan.
for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

model.summary()

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(NEW_MODEL_PATH),
        monitor="val_loss",
        save_best_only=True,
        verbose=1,
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
        verbose=1,
    ),
]

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
)

# Simpan bobot akhir jika callback belum menghasilkan file.
# ModelCheckpoint menyimpan model terbaik berdasarkan val_loss.
if not NEW_MODEL_PATH.exists():
    model.save(NEW_MODEL_PATH)

# =========================
# 6. EVALUASI MODEL BARU
# =========================

print("\nMemuat model hasil fine-tuning...")
best_model = tf.keras.models.load_model(NEW_MODEL_PATH)

test_loss, test_accuracy = best_model.evaluate(test_ds, verbose=1)

print(f"\nTest loss     : {test_loss:.4f}")
print(f"Test accuracy : {test_accuracy:.2%}")

probabilities = best_model.predict(test_ds)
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

print("\nConfusion matrix:")
print(confusion_matrix(test_labels, predicted_labels, labels=[0, 1, 2]))

print(f"\nModel lama tetap ada: {OLD_MODEL_PATH}")
print(f"Model baru tersimpan: {NEW_MODEL_PATH}")
