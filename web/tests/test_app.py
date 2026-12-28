import pytest
import io
import numpy as np
import cv2
from PIL import Image
from app import app
from ai_engine import safe_medical_align, check_and_fix_orientation, analyze_spine_image

# --- TEST AYARLARI (FIXTURES) ---
@pytest.fixture
def client():
    """Flask uygulamasının test versiyonunu ayağa kaldırır."""
    app.config['TESTING'] = True
    app.config['WTF_CSRF_ENABLED'] = False
    with app.test_client() as client:
        yield client

# ==============================================================================
# 1. FLASK API VE ROTA TESTLERİ
# ==============================================================================
def test_anasayfa_yonlendirmesi(client):
    """Giriş yapmamış bir kullanıcının anasayfaya (/) girmeye çalıştığında login'e yönlendirildiğini (302) test eder."""
    response = client.get('/')
    assert response.status_code == 302

def test_api_analyze_endpoint_bos_istek(client):
    """API'ye dosya olmadan istek atıldığında sunucunun çökmeden 400 hatası döndüğünü test eder."""
    response = client.post('/api/analyze')
    assert response.status_code == 400
    assert b"bulunamadi" in response.data or b"error" in response.data

def test_basarisiz_analiz_normal_sonuc_donmez(client):
    """Okunamayan dosyanın "Normal" teşhisi yerine hata döndürdüğünü test eder."""
    response = client.post('/api/analyze', data={'file': (io.BytesIO(b'bozuk'), 'bozuk.jpg')})
    assert response.status_code == 422
    assert response.get_json()['success'] is False

def test_hatali_doktor_kodu_reddedilir(client):
    """Yanlış kodla doktor kaydının reddedildiğini ve uyarının gösterildiğini test eder."""
    response = client.post('/register', data={
        'username': 'test', 'password': 'test', 'role': 'doctor', 'doctor_code': 'yanlis'
    }, follow_redirects=True)
    assert 'Hatalı Doktor Kodu!' in response.get_data(as_text=True)

# ==============================================================================
# 2. YAPAY ZEKA GÖRÜNTÜ İŞLEME TESTLERİ (KIRILMAZLIK)
# ==============================================================================
def test_safe_medical_align_kirilmazlik():
    """Yapay zeka hizalama fonksiyonuna kapkaranlık sahte bir resim gönderilince çökmemesini test eder."""
    # Siyah bir resim (500x500 RGB) oluştur
    dummy_img = np.zeros((500, 500, 3), dtype=np.uint8)
    
    try:
        sonuc = safe_medical_align(dummy_img)
        assert sonuc is not None
        assert sonuc.shape[2] == 3 # Görüntü hala renkli formunda mı?
    except Exception as e:
        pytest.fail(f"safe_medical_align çöktü! Hata: {e}")

def test_check_and_fix_orientation_ters_resim():
    """Baş aşağı yön dedektörünün, üstü parlak sahte bir resmi başarıyla tersine (180) çevirdiğini test eder."""
    # Üst yarısı bembeyaz (parlak), alt yarısı siyah bir sahte röntgen oluştur
    dummy_img = np.zeros((400, 200, 3), dtype=np.uint8)
    dummy_img[0:150, :] = 255 # Üst kısım parlak (leğen kemiği yukarıda gibi)
    
    try:
        sonuc = check_and_fix_orientation(dummy_img)
        # Siyah/Beyaz ortalamalarına bakarak 180 derece dönüp dönmediğini doğrulayabiliriz
        # Eğer döndüyse, artık alt kısım bembeyaz olmalıdır.
        mean_top = np.mean(sonuc[0:100, :])
        mean_bottom = np.mean(sonuc[300:400, :])
        
        assert mean_bottom > mean_top # Alt kısım artık daha parlak olmalı
    except Exception as e:
        pytest.fail(f"check_and_fix_orientation çöktü! Hata: {e}")

def test_analyze_spine_image_sahte_dosya():
    """U-Net ve YOLO pipeline'ının tamamına basit bir beyaz resim atıldığında 500 hatası verip çökmemesini test eder."""
    # Bellekte sahte bir resim dosyası yarat
    img = Image.new('RGB', (500, 1000), color = 'white')
    img_byte_arr = io.BytesIO()
    img.save(img_byte_arr, format='JPEG')
    img_byte_arr.seek(0)
    
    try:
        # Modeli sahte resimle çalıştır
        final_b64, prep_b64, angle, mask_b64 = analyze_spine_image(img_byte_arr, apply_yolo=False)
        # Kodun çökmediğinden ve string/null değerler döndüğünden emin ol
        assert angle is not None
    except Exception as e:
        pytest.fail(f"Ana analiz motoru çöktü! Hata: {e}")
