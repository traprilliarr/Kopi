# Import pustaka (library) yang bakal dipake
import os
import numpy as np
import tempfile
import uuid
import atexit
from flask import Flask, request, render_template
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, accuracy_score

# Ngebuat aplikasi Flask, ini tempat jalanin web nyo
app = Flask(__name__)

# Lokasi model CNN kau disimpan
MODEL_PATH = r'C:\Kopi\model\coffee_cnn_model.h5'
# Lokasi data uji untuk nguji model
TEST_DIR = r'C:\Users\asus\Documents\Kuliah\SKRIPSI\Klasifikasi_Coffee_Beans\data\test'

# Nyiapkan folder sementara tempat nyimpan gambar upload
UPLOAD_FOLDER = os.path.join(tempfile.gettempdir(), 'flask_coffee_uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)  # bikin folder kalo belum ado

# Nge-load model CNN
MODEL = None
try:
    MODEL = load_model(MODEL_PATH, compile=False)
    print(f"[INFO] Model berhasil dimuat dari: {MODEL_PATH}")
except Exception as e:
    print(f"[ERROR] Gagal muat model: {e}")

# Fungsi ini buat ngehapus file upload pas program ditutup
def cleanup_temp_folder():
    for filename in os.listdir(UPLOAD_FOLDER):
        try:
            os.remove(os.path.join(UPLOAD_FOLDER, filename))
        except:
            pass

# Daftarkan fungsi di atas supaya otomatis dijalankan pas program berhenti
atexit.register(cleanup_temp_folder)

# Ukuran gambar yang dipake model
TARGET_SIZE = (224, 224)
# Nama kelas yang bisa dikenali model
CLASS_NAMES = ['bad', 'good']

# Fungsi buat nebak gambar kopi (baik atau buruk)
def model_predict(img_path, model):
    from tensorflow.keras.preprocessing import image
    
    # 📸 Baca gambar dari path dan ubah ukurannyo jadi sesuai yang dilatih model
    img = image.load_img(img_path, target_size=TARGET_SIZE)
    
    # 🔢 Ubah gambar jadi array angka (tiap pixel jadi nilai RGB antara 0–255)
    x = image.img_to_array(img)
    
    # ⚖️ Normalisasi nilai pixel biar di rentang 0–1 (dibagi 255)
    # Tujuannyo:
    # - Biar model lebih stabil pas ngitung (angka ndak terlalu besar)
    # - Ngebantu proses prediksi/training lebih cepat
    # - Karena waktu dilatih, model juga pake data 0–1, jadi biar konsisten
    x = x / 255.0
    
    # ➕ Tambah dimensi biar formatnyo sesuai input model (misal dari (224,224,3) jadi (1,224,224,3))
    x = np.expand_dims(x, axis=0)
    
    # 🧠 Jalankan prediksi pakai model CNN
    preds = model.predict(x, verbose=0)[0]
    
    # 📊 Hasil prediksi berupa probabilitas untuk tiap kelas
    # Misal: [0.12, 0.88] artinyo:
    # - 0.12 = kemungkinan gambar “bad”
    # - 0.88 = kemungkinan gambar “good”
    # Kita ambil nilai paling tinggi kareno itu yang paling mungkin benar
    predicted_idx = np.argmax(preds)
    
    # 🏷️ Ambil label kelas sesuai indeks tertinggi
    label = CLASS_NAMES[predicted_idx]
    
    # 🔢 Ambil juga tingkat keyakinan (probabilitas tertinggi) dalam persen
    confidence = float(np.max(preds)) * 100
    
    # 🔁 Balikin hasil prediksi (label dan tingkat keyakinan)
    return label, confidence


# Halaman utama web
@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

# Route buat upload gambar dan prediksi
@app.route('/predict', methods=['POST'])
def upload():
    if MODEL is None:
        return render_template('index.html', error_text="Model belum dimuat.")
    if 'file' not in request.files or request.files['file'].filename == '':
        return render_template('index.html', error_text="Belum ado file yang dipilih.")

    # Simpan file upload sementara
    f = request.files['file']
    filename = str(uuid.uuid4()) + os.path.splitext(f.filename)[1]  # nama unik
    file_path = os.path.join(UPLOAD_FOLDER, filename)
    f.save(file_path)

    try:
        # Prediksi gambar
        label, confidence = model_predict(file_path, MODEL)
        os.remove(file_path)  # hapus file sesudah dipakai
        return render_template(
            'index.html',
            prediction_text=f"Jenis Kopi: {label}",
            confidence_text=f"Tingkat Keyakinan: {confidence:.2f}%"
        )
    except Exception as e:
        print(f"[ERROR] Prediksi gagal: {e}")
        if os.path.exists(file_path):
            os.remove(file_path)
        return render_template('index.html', error_text=f"Error prediksi: {e}")

# Route buat evaluasi model pakai data test
@app.route('/evaluate', methods=['GET'])
def evaluate():
    if MODEL is None:
        return render_template('index.html', error_text="Model gagal dimuat.")

    try:
        # Siapkan data test
        test_datagen = ImageDataGenerator(rescale=1./255)
        test_generator = test_datagen.flow_from_directory(
            TEST_DIR,
            target_size=TARGET_SIZE,
            batch_size=32,
            class_mode='categorical',
            shuffle=False
        )

        # Jalankan prediksi untuk semua gambar test
        preds = MODEL.predict(test_generator, verbose=0)
        y_pred = np.argmax(preds, axis=1)
        y_true = test_generator.classes
        class_labels = list(test_generator.class_indices.keys())

        # Hitung akurasi dan laporan klasifikasi
        acc = accuracy_score(y_true, y_pred)
        report = classification_report(y_true, y_pred, target_names=class_labels, zero_division=0)

        # Ubah hasil jadi format HTML biar bisa ditampilkan
        report_html = f"<pre>{report}</pre>"

        # Kirim hasil evaluasi ke halaman
        return render_template(
            'index.html',
            eval_text=f"Akurasi Model: {acc*100:.2f}%",
            report_html=report_html
        )
        
    except Exception as e:
        print(f"[ERROR] Evaluasi gagal: {e}")
        return render_template('index.html', error_text=f"Error evaluasi: {e}")

# Jalankan aplikasi di localhost port 8080
if __name__ == '__main__':
    app.run(debug=True, use_reloader=False, port=8080)
