# %% [markdown]
# # ME4: Dolphin vs Whale - CNN Transfer Learning
# Dataset: https://www.kaggle.com/datasets/hariharanalm/dolphin-vs-whale
#
# LESSON LEARNED FROM FE5: don't trust a dataset's own train/validation split
# blindly - merge everything into one pool and create our own clean,
# stratified split from the start. This avoids the FE5 problem where the
# original validation folder came from a different distribution than train.

# %% [markdown]
# ## Step 1: Imports

# %%
import os
import json
import shutil
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import seaborn as sns

print("TensorFlow version:", tf.__version__)

# %% [markdown]
# ## Step 2: Point to the raw downloaded dataset
# UPDATE these two folder names to match whatever you actually see after
# extracting the Kaggle zip - check with `dir` in PowerShell first.
# Example assumes: dataset/Dolphin/*.jpg and dataset/Whale/*.jpg
# (all images in one folder each, no pre-made train/test split needed -
#  we build our own below)

# %%
RAW_DIR = "dataset"                 # the extracted Kaggle folder
CLASS_FOLDERS = {"Dolphin": "Dolphin", "Whale": "Whale"}  # update names if different

# %% [markdown]
# ## Step 3: Check the raw class balance BEFORE doing anything else
# This is the check we should have done first on FE5 - catching an
# imbalance here takes 5 seconds and saves hours of confused debugging later.

# %%
counts = {}
for label, folder in CLASS_FOLDERS.items():
    path = os.path.join(RAW_DIR, folder)
    counts[label] = len(os.listdir(path))
    print(f"{label}: {counts[label]} images")

total = sum(counts.values())
for label, c in counts.items():
    print(f"  {label} makes up {c/total:.1%} of the dataset")

# If one class is more than roughly 60/40 vs the other, class_weight
# (Step 8 below) will handle it automatically - no folder changes needed.

# %% [markdown]
# ## Step 4: Build our own clean, stratified 70/15/15 train/val/test split
# This guarantees train, validation, and test all come from the exact same
# distribution - the mismatch that broke FE5's original split.

# %%
all_files = []
all_labels = []
for label, folder in CLASS_FOLDERS.items():
    folder_path = os.path.join(RAW_DIR, folder)
    for fname in os.listdir(folder_path):
        all_files.append(os.path.join(folder_path, fname))
        all_labels.append(label)

print("Total images found:", len(all_files))

# First split off test (15%)
trainval_files, test_files, trainval_labels, test_labels = train_test_split(
    all_files, all_labels, test_size=0.15, stratify=all_labels, random_state=42)

# Then split the remainder into train (70% overall) / val (15% overall)
train_files, val_files, train_labels, val_labels = train_test_split(
    trainval_files, trainval_labels, test_size=0.176,  # 0.176 * 0.85 ~= 0.15
    stratify=trainval_labels, random_state=42)

print(f"Train: {len(train_files)}  Val: {len(val_files)}  Test: {len(test_files)}")

# %% [markdown]
# ## Step 5: Physically rebuild the folders with our new split
# Filenames are prefixed with a source tag to avoid the silent-overwrite
# bug we hit on FE5 when two folders happened to share a filename.

# %%
splits = {
    "me4_train": (train_files, train_labels),
    "me4_val": (val_files, val_labels),
    "me4_test": (test_files, test_labels),
}

for split_name, (files, labels) in splits.items():
    for label in CLASS_FOLDERS:
        os.makedirs(f"{split_name}/{label}", exist_ok=True)
    for i, (f, lbl) in enumerate(zip(files, labels)):
        new_name = f"{i}_{os.path.basename(f)}"
        shutil.copy(f, f"{split_name}/{lbl}/{new_name}")

print("Rebuilt me4_train/, me4_val/, me4_test/ folders")

# %% [markdown]
# ## Step 6: Load images from the new split folders

# %%
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

train_ds = tf.keras.utils.image_dataset_from_directory(
    "me4_train", image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode="binary")

val_ds = tf.keras.utils.image_dataset_from_directory(
    "me4_val", image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode="binary")

test_ds = tf.keras.utils.image_dataset_from_directory(
    "me4_test", image_size=IMG_SIZE, batch_size=BATCH_SIZE,
    label_mode="binary", shuffle=False)

class_names = train_ds.class_names
print("Classes:", class_names)   # confirm order, e.g. ['Dolphin', 'Whale']

# %% [markdown]
# ## Step 7: Compute class weights (protects against imbalance automatically)
# Even if Step 3 showed a fairly balanced dataset, this costs nothing and
# guards against any imbalance introduced by the resplit.

# %%
y_train_flat = np.concatenate([y.numpy() for x, y in train_ds]).flatten()
weights = compute_class_weight(class_weight="balanced",
                                classes=np.unique(y_train_flat), y=y_train_flat)
class_weight_dict = dict(enumerate(weights))
print("Class weights:", class_weight_dict, "-> maps to", class_names)

# %% [markdown]
# ## Step 8: Data augmentation

# %%
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.15),
    layers.RandomZoom(0.15),
    layers.RandomContrast(0.1),
])

# %% [markdown]
# ## Step 9: Preprocess for MobileNetV2 and enable performance caching

# %%
def prepare(ds, augment=False):
    ds = ds.map(lambda x, y: (preprocess_input(x), y), num_parallel_calls=tf.data.AUTOTUNE)
    if augment:
        ds = ds.map(lambda x, y: (data_augmentation(x, training=True), y),
                    num_parallel_calls=tf.data.AUTOTUNE)
    return ds.cache().prefetch(tf.data.AUTOTUNE)

train_ds_prepped = prepare(train_ds, augment=True)
val_ds_prepped = prepare(val_ds)
test_ds_prepped = prepare(test_ds)

# %% [markdown]
# ## Step 10: Build the transfer-learning model

# %%
base_model = MobileNetV2(input_shape=IMG_SIZE + (3,), include_top=False, weights="imagenet")
base_model.trainable = False

inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
x = base_model(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(1, activation="sigmoid")(x)

model = models.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)
model.summary()

# %% [markdown]
# ## Step 11: Train (feature-extraction phase - base model frozen)
# class_weight is passed here so the model doesn't default toward the
# majority class - this is the fix we identified as likely for FE5's
# Fresh-recall problem, applied preemptively here.

# %%
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=4, restore_best_weights=True)

history = model.fit(
    train_ds_prepped,
    validation_data=val_ds_prepped,
    epochs=15,
    class_weight=class_weight_dict,
    callbacks=[early_stop]
)

# %% [markdown]
# ## Step 12: Evaluate on the held-out test set BEFORE fine-tuning
# Checking here first tells us if the frozen-base model alone is already
# solid, before we risk fine-tuning overfitting it (what happened on FE5).

# %%
test_loss, test_acc = model.evaluate(test_ds_prepped)
print(f"Test Accuracy (before fine-tuning): {test_acc:.2%}")

# %% [markdown]
# ## Step 13: Fine-tune the top layers of MobileNetV2 (lighter touch than FE5)
# Only unfreezing 10 layers this time (vs 20 on FE5), with more patience,
# since aggressive fine-tuning was a suspect in FE5's overfitting.

# %%
base_model.trainable = True
for layer in base_model.layers[:-10]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

fine_tune_history = model.fit(
    train_ds_prepped,
    validation_data=val_ds_prepped,
    epochs=8,
    class_weight=class_weight_dict,
    callbacks=[early_stop]
)

# %% [markdown]
# ## Step 14: Evaluate on the test set AFTER fine-tuning
# Compare this number to Step 12's - if it's WORSE, fine-tuning hurt
# generalization (like FE5) and you should keep the Step 12 model instead.

# %%
test_loss_ft, test_acc_ft = model.evaluate(test_ds_prepped)
print(f"Test Accuracy (after fine-tuning): {test_acc_ft:.2%}")
print(f"Before fine-tuning was: {test_acc:.2%}")
print("Fine-tuning helped." if test_acc_ft > test_acc else "Fine-tuning HURT - consider using the Step 12 model instead.")

# %% [markdown]
# ## Step 15: Plot training curves

# %%
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='train acc')
plt.plot(history.history['val_accuracy'], label='val acc')
plt.legend(); plt.title("Accuracy (feature-extraction phase)")

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='train loss')
plt.plot(history.history['val_loss'], label='val loss')
plt.legend(); plt.title("Loss (feature-extraction phase)")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Step 16: Confusion matrix and classification report (final model)

# %%
y_true = np.concatenate([y.numpy() for x, y in test_ds], axis=0).flatten()
y_pred_prob = model.predict(test_ds_prepped)
y_pred = (y_pred_prob > 0.5).astype(int).flatten()

print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))

cm = confusion_matrix(y_true, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names)
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("Confusion Matrix")
plt.show()

# %% [markdown]
# ## Step 17: Save the trained model + class order

# %%
model.save("me4_dolphin_whale_classifier.keras")
with open("class_names.json", "w") as f:
    json.dump(class_names, f)
print("Saved: me4_dolphin_whale_classifier.keras and class_names.json")
print("Class order:", class_names)
