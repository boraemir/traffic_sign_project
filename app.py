from flask import Flask, render_template, request, redirect, url_for
import os
import tensorflow as tf
from tensorflow.keras.models import load_model
import numpy as np
from PIL import Image, ImageOps
from werkzeug.utils import secure_filename

app = Flask(__name__)

# Ayarlar
UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024 # Max 16MB dosya boyutu

# Yükleme klasörü yoksa oluştur
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Modeli Yükle
print("Model yükleniyor...")
model = load_model('trafik_levhasi_modeli.h5')
print("Model yüklendi!")

# Sınıflar
classes = { 
    0:'Hız Limiti (20km/s)', 1:'Hız Limiti (30km/s)', 2:'Hız Limiti (50km/s)', 
    3:'Hız Limiti (60km/s)', 4:'Hız Limiti (70km/s)', 5:'Hız Limiti (80km/s)', 
    6:'Hız Limiti Sonu (80km/s)', 7:'Hız Limiti (100km/s)', 8:'Hız Limiti (120km/s)', 
    9:'Geçiş Yok', 10:'3.5 Ton Üzeri Araçlar Giremez', 11:'Kavşakta Geçiş Hakkı', 
    12:'Ana Yol', 13:'Yol Ver', 14:'Dur', 
    15:'Taşıt Giremez', 16:'3.5 Ton Üzeri Araçlar Giremez', 17:'Girişi Olmayan Yol', 
    18:'Genel Tehlike', 19:'Sola Tehlikeli Viraj', 20:'Sağa Tehlikeli Viraj', 
    21:'Çift Viraj (İlki Sola)', 22:'Engebeli Yol', 23:'Kaygan Yol', 
    24:'Sağdan Daralan Yol', 25:'Yol Çalışması', 26:'Trafik Işıkları', 
    27:'Yaya Geçidi', 28:'Okul Geçidi', 29:'Bisiklet Geçidi', 
    30:'Buzlanma/Kar Tehlikesi', 31:'Vahşi Hayvan Çıkabilir', 
    32:'Tüm Hız ve Geçiş Kısıtlamalarının Sonu', 33:'Sağa Mecburi Yön', 
    34:'Sola Mecburi Yön', 35:'İleri ve Sağa Mecburi Yön', 
    36:'İleri ve Sola Mecburi Yön', 37:'Mecburi Düz Git', 
    38:'Sağdan Veya Soldan Gidiniz', 39:'Sağdan Gidiniz', 
    40:'Döner Kavşak', 41:'Geçiş Yasağı Sonu', 
    42:'3.5 Ton Üzeri Araçlar İçin Geçiş Yasağı Sonu' 
}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def predict_image(image_path):
    # Resmi aç ve işle
    image = Image.open(image_path)
    image = ImageOps.fit(image, (30, 30), Image.Resampling.LANCZOS)
    image_array = np.asarray(image)
    
    # Normalize et
    normalized_image_array = (image_array.astype(np.float32) / 255.0)
    
    # Modele uygun boyuta getir (1, 30, 30, 3)
    data = np.ndarray(shape=(1, 30, 30, 3), dtype=np.float32)
    data[0] = normalized_image_array
    
    # Tahmin
    prediction = model.predict(data)
    index = np.argmax(prediction)
    confidence = np.max(prediction)
    
    return classes[index], confidence

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        # Dosya kontrolü
        if 'file' not in request.files:
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            return redirect(request.url)
        
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_path)
            
            # Tahmin yap
            label, confidence = predict_image(file_path)
            confidence_score = int(confidence * 100)
            
            return render_template('index.html', 
                                   label=label, 
                                   confidence=confidence_score, 
                                   image_path=file_path)
            
    return render_template('index.html', label=None)

if __name__ == '__main__':
    app.run(debug=True)