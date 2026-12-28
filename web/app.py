import io
import logging
import os

import requests
from dotenv import load_dotenv
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, session
from sqlalchemy.exc import IntegrityError
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
from flask_login import LoginManager, login_user, login_required, logout_user, current_user
from datetime import datetime, timedelta
from supabase import create_client, Client
from ai_engine import analyze_spine_image
from models import db, User, Image

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def require_env(name):
    """Zorunlu ortam değişkenini okur; tanımlı değilse açıklayıcı hata verir."""
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"{name} tanımlı değil. .env.example dosyasını .env olarak kopyalayıp doldurun.")
    return value


app = Flask(__name__)

# --- TEMPLATE FILTER ---
@app.template_filter('date_tr')
def date_tr_filter(dt):
    if dt is None:
        return ""
    return (dt + timedelta(hours=3)).strftime('%d.%m.%Y %H:%M')

# --- DIAGNOSIS ---
def get_diagnosis_data(angle_str):
    try:
        angle = float(angle_str)
    except (TypeError, ValueError):
        return "Tanımsız", "#95a5a6"

    if angle < 10:
        return "Normal (Skolyoz Yok)", "#27ae60"
    elif 10 <= angle < 25:
        return "Hafif Skolyoz", "#f1c40f"
    elif 25 <= angle < 40:
        return "Orta Derece Skolyoz", "#e67e22"
    elif 40 <= angle < 80:
        return "Şiddetli Skolyoz", "#c0392b"
    else:
        return "Çok Şiddetli Skolyoz", "#8e44ad"

# --- CONFIG ---
app.config.update(
    SECRET_KEY=require_env('SECRET_KEY'),
    SQLALCHEMY_DATABASE_URI=require_env('DATABASE_URL'),
    SQLALCHEMY_TRACK_MODIFICATIONS=False,

    # SESSION AYARLARI
    PERMANENT_SESSION_LIFETIME=timedelta(minutes=15),
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE='Lax',
    SESSION_COOKIE_SECURE=False
)

# --- SUPABASE ---
SUPABASE_URL = require_env('SUPABASE_URL')
SUPABASE_KEY = require_env('SUPABASE_KEY')
SUPABASE_BUCKET = os.environ.get('SUPABASE_BUCKET', 'images')

# Doktor kaydı için doğrulama kodu (tanımlı değilse doktor kaydı kapalıdır)
DOCTOR_CODE = os.environ.get('DOCTOR_CODE')

supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

# --- DB & LOGIN ---
db.init_app(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'
login_manager.session_protection = "strong"

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# --- SESSION CONTROL ---
@app.before_request
def make_session_permanent():
    session.permanent = True

# --- CACHE DISABLE ---
@app.after_request
def add_header(response):
    response.cache_control.no_store = True
    response.cache_control.no_cache = True
    response.cache_control.must_revalidate = True
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response

# --- ROUTES ---

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        role = request.form.get('role')
        doctor_code = request.form.get('doctor_code')

        if role == 'doctor' and (not DOCTOR_CODE or doctor_code != DOCTOR_CODE):
            flash('Hatalı Doktor Kodu!', 'error')
            return redirect(url_for('register'))

        hashed_password = generate_password_hash(password)
        new_user = User(username=username, password=hashed_password, role=role)

        try:
            db.session.add(new_user)
            db.session.commit()
            flash('Kayıt başarılı!', 'success')
            return redirect(url_for('login'))
        except IntegrityError:
            db.session.rollback()
            flash('Kullanıcı adı alınmış.', 'error')

    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('upload_file'))

    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        user = User.query.filter_by(username=username).first()

        if user and check_password_hash(user.password, password):
            login_user(user)
            session.permanent = True
            return redirect(url_for('upload_file'))
        else:
            flash('Hatalı giriş.', 'error')

    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    session.clear()
    return redirect(url_for('login'))

@app.route('/', methods=['GET', 'POST'])
@login_required
def upload_file():
    if request.method == 'POST':
        if 'file' not in request.files:
            return render_template('index.html', error="Dosya yok.")

        file = request.files['file']
        patient_name = current_user.username if current_user.role != 'doctor' else request.form.get('patient_name')

        if not patient_name:
            return render_template('index.html', error="Hasta adı giriniz.")

        if file.filename == '':
            return render_template('index.html', error="Lütfen bir dosya seçin.")

        if file:
            try:
                filename = secure_filename(file.filename)
                unique_filename = f"{current_user.id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{filename}"

                # Supabase Yükleme Adımı
                supabase.storage.from_(SUPABASE_BUCKET).upload(
                    unique_filename,
                    file.read(),
                    {"content-type": file.content_type}
                )

                image_url = supabase.storage.from_(SUPABASE_BUCKET).get_public_url(unique_filename)

                # Veritabanına Kayıt Adımı
                new_image = Image(
                    filename=image_url,
                    user_id=str(current_user.id),
                    patient_name=patient_name
                )

                db.session.add(new_image)
                db.session.commit()
                logger.info("Görüntü kaydedildi (ID: %s)", new_image.id)

                return redirect(url_for('process_image', image_id=new_image.id))

            except Exception as e:
                logger.exception("Yükleme veya veritabanı hatası")
                return render_template('index.html', error=f"Sistem Hatası: {e}")

    return render_template('index.html', name=current_user.username, role=current_user.role)

@app.route('/dashboard')
@login_required
def dashboard():
    search = request.args.get('search')
    query = Image.query.filter_by(user_id=str(current_user.id))

    if search:
        query = query.filter(Image.patient_name.ilike(f"%{search}%"))

    return render_template(
        'dashboard.html',
        images=query.order_by(Image.upload_date.desc()).all(),
        name=current_user.username,
        role=current_user.role
    )

@app.route('/process/<int:image_id>')
@login_required
def process_image(image_id):
    try:
        img_rec = Image.query.get_or_404(image_id)

        if str(img_rec.user_id) != str(current_user.id):
            return redirect(url_for('dashboard'))

        resp = requests.get(img_rec.filename)
        if resp.status_code != 200:
            return render_template('process.html', error="Resim Supabase'den indirilemedi. Lütfen bağlantınızı kontrol edin.")

        # Kırpma ve hizalama için YOLO aşaması etkin
        results = analyze_spine_image(io.BytesIO(resp.content), apply_yolo=True)

        # Analiz başarısız olursa görüntü yerine None döner
        if results[0] is None:
            return render_template('process.html', error="Yapay zeka bu görüntüyü işleyemedi. Lütfen daha net bir fotoğraf yükleyin.")

        processed_base64 = results[0]
        preprocessed_base64 = results[1]
        cobb_angle = results[2]
        mask_image = results[3] if len(results) > 3 else None

        diag_text, diag_color = get_diagnosis_data(cobb_angle)

        return render_template(
            'process.html',
            filename=img_rec.filename,
            processed_image_data=processed_base64,
            preprocessed_image=preprocessed_base64,
            mask_image=mask_image,
            cobb_angle=cobb_angle,
            diagnosis=diag_text,
            diagnosis_color=diag_color,
            name=current_user.username,
            role=current_user.role
        )

    except Exception as e:
        logger.exception("Web analizi başarısız")
        return render_template('process.html', error=f"Arka planda kritik bir hata oluştu: {e}")

# --- API ---
@app.route('/api/analyze', methods=['POST'])
def api_analyze_image():
    if 'file' not in request.files:
        return jsonify({"success": False, "error": "İstekte 'file' adında bir dosya bulunamadı."}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"success": False, "error": "Herhangi bir dosya seçilmedi."}), 400

    try:
        file_bytes = io.BytesIO(file.read())
        
        # YOLO'yu aktif ediyoruz
        results = analyze_spine_image(file_bytes, apply_yolo=True)
        
        # Başarısız analiz 0.00° ile "Normal" sonuç gibi gösterilmemeli
        if results[0] is None:
            return jsonify({"success": False, "error": "Görüntü analiz edilemedi. Lütfen daha net bir görüntü yükleyin."}), 422

        processed_base64 = results[0] # Çizgili Sonuç
        preprocessed_base64 = results[1] # Ham Görüntü
        cobb_angle = results[2]
        mask_image = results[3] # Segmentasyon Maskesi

        diag_text, diag_color = get_diagnosis_data(cobb_angle)

        return jsonify({
            "success": True,
            "data": {
                "cobb_angle": cobb_angle,
                "diagnosis": diag_text,
                "diagnosis_color": diag_color,
                "analyzed_image_url": processed_base64,
                "segmented_image_url": mask_image,
                "preprocessed_image_url": preprocessed_base64 # React Native'e ham görüntüyü de yolluyoruz
            }
        }), 200

    except Exception as e:
        return jsonify({"success": False, "error": f"Analiz sırasında hata: {str(e)}"}), 500

# --- RUN ---
if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    # 0.0.0.0: aynı ağdaki telefonun sunucuya erişebilmesi için
    app.run(
        host=os.environ.get('HOST', '127.0.0.1'),
        port=int(os.environ.get('PORT', 5000)),
        debug=os.environ.get('FLASK_DEBUG') == '1',
    )
