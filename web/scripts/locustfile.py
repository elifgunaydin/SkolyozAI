"""Yük testi.

Kullanım: TEST_IMAGE=<röntgen.jpg> locust -f scripts/locustfile.py --host http://127.0.0.1:5000
"""
import os

from locust import HttpUser, task, between

class SkolyozKullanicisi(HttpUser):
    # Her bir sanal kullanıcı, bir istek attıktan sonra 1 ile 3 saniye arasında bekleyecek (gerçek insan gibi)
    wait_time = between(1, 3)

    @task
    def analiz_istegi_gonder(self):
        """
        Sanal kullanıcı, API'ye bir röntgen fotoğrafı gönderir ve sonucun dönmesini bekler.
        """
        resim_dosyasi_adi = os.environ['TEST_IMAGE']
        
        try:
            with open(resim_dosyasi_adi, 'rb') as resim:
                # FormData formatında fotoğrafı API'mize postluyoruz
                self.client.post(
                    "/api/analyze", 
                    files={"file": resim},
                    name="/api/analyze" # Locust panelinde bu isimle görünecek
                )
        except FileNotFoundError:
            print(f"HATA: '{resim_dosyasi_adi}' adlı test resmi klasörde bulunamadı!")
