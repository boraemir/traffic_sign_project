import numpy as np
import matplotlib.pyplot as plt
import os
from PIL import Image
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPool2D, Dense, Flatten, Dropout, BatchNormalization
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# --- AYARLAR ---
data_dir = 'gtsrb-german-traffic-sign'
train_path = os.path.join(data_dir, 'Train')
IMG_HEIGHT = 30
IMG_WIDTH = 30
channels = 3
NUM_CATEGORIES = 43

print("Veriler yükleniyor (PIL ile RGB modunda)...")

image_data = []
image_labels = []

for i in range(NUM_CATEGORIES):
    path = os.path.join(train_path, str(i))
    images = os.listdir(path)
    
    for img in images:
        try:
            # DÜZELTME: cv2 yerine direkt PIL kullanıyoruz.
            # Böylece hem eğitim hem test RGB formatında oluyor.
            image = Image.open(os.path.join(path, img))
            image = image.resize((IMG_HEIGHT, IMG_WIDTH)) # Boyutlandırma
            image_data.append(np.array(image))
            image_labels.append(i)
        except:
            print("Hata: " + img)

image_data = np.array(image_data)
image_labels = np.array(image_labels)

# Verileri karıştır
shuffle_indexes = np.arange(image_data.shape[0])
np.random.shuffle(shuffle_indexes)
image_data = image_data[shuffle_indexes]
image_labels = image_labels[shuffle_indexes]

# Eğitim ve Doğrulama seti ayırma
X_train, X_val, y_train, y_val = train_test_split(image_data, image_labels, test_size=0.2, random_state=42)

# Normalizasyon
X_train = X_train.astype('float32') / 255.0
X_val = X_val.astype('float32') / 255.0

# One-hot encoding
y_train = to_categorical(y_train, NUM_CATEGORIES)
y_val = to_categorical(y_val, NUM_CATEGORIES)

# --- VERİ ÇOĞALTMA (Augmentation) ---
# Modeli daha zor şartlara hazırlar (hafif döndürme, kaydırma vb.)
datagen = ImageDataGenerator(
    rotation_range=10,
    zoom_range=0.15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=False # Trafik levhalarında aynalama yapılmaz (Okların yönü değişir!)
)
datagen.fit(X_train)

# --- İYİLEŞTİRİLMİŞ MODEL MİMARİSİ ---
model = Sequential([
    Conv2D(filters=32, kernel_size=(3,3), activation='relu', input_shape=(IMG_HEIGHT,IMG_WIDTH,channels)),
    Conv2D(filters=32, kernel_size=(3,3), activation='relu'),
    MaxPool2D(pool_size=(2, 2)),
    Dropout(rate=0.25),
    
    Conv2D(filters=64, kernel_size=(3, 3), activation='relu'),
    Conv2D(filters=64, kernel_size=(3, 3), activation='relu'),
    MaxPool2D(pool_size=(2, 2)),
    Dropout(rate=0.25),
    
    # Ekstra bir katman daha ekledik daha iyi öğrenmesi için
    Conv2D(filters=128, kernel_size=(3, 3), activation='relu'),
    MaxPool2D(pool_size=(2, 2)),
    Dropout(rate=0.25),
    
    Flatten(),
    Dense(512, activation='relu'),
    Dropout(rate=0.5),
    Dense(NUM_CATEGORIES, activation='softmax')
])

model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

print("Model eğitimi başlıyor (Augmentation ile)...")
epochs = 20 # Veri çoğaltma olduğu için epoch'u biraz artırdık
history = model.fit(datagen.flow(X_train, y_train, batch_size=32), 
                    epochs=epochs, 
                    validation_data=(X_val, y_val))

print("Model kaydediliyor...")
model.save("trafik_levhasi_modeli.h5")

# Grafikleri çiz
plt.figure(figsize=(14, 5))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Eğitim')
plt.plot(history.history['val_accuracy'], label='Doğrulama')
plt.title('Doğruluk')
plt.legend()
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Eğitim')
plt.plot(history.history['val_loss'], label='Doğrulama')
plt.title('Kayıp')
plt.legend()
plt.savefig("egitim_grafikleri.png")
print("Tamamlandı.")