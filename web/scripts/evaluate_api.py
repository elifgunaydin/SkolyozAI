"""API üzerinden test kümesinde MAE ve RMSE hesaplar.

Kullanım: python scripts/evaluate_api.py --images <klasör> --labels <Cobb.txt>
Etiket satırı biçimi: dosya.jpg,açı1,açı2,...
"""
import argparse
import math
import os

import requests



def parse_ground_truth(txt_path):
    ground_truths = {}
    with open(txt_path, 'r') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) >= 2:
                filename = parts[0]
                # Yanındaki tüm açı değerlerini ondalıklı sayıya (float) çevir
                angles = [float(x) for x in parts[1:] if x.strip()]
                # En büyük açıyı gerçek açı (ground truth) olarak kabul et
                max_angle = max(angles)
                ground_truths[filename] = max_angle
    return ground_truths

def run_test(api_url, image_dir, label_file):
    ground_truths = parse_ground_truth(label_file)
    total_error = 0
    total_squared_error = 0 # RMSE için eklendi
    successful_tests = 0
    
    print(f"Toplam {len(ground_truths)} görüntü test edilecek...\n")
    print("-" * 60)
    print(f"{'Dosya Adı':<15} | {'Gerçek Açı':<12} | {'Yapay Zeka':<12} | {'Sapma (Hata)'}")
    print("-" * 60)
    
    for filename, true_angle in ground_truths.items():
        img_path = os.path.join(image_dir, filename)
        
        if not os.path.exists(img_path):
            continue # Klasörde resim yoksa atla
            
        try:
            with open(img_path, 'rb') as img_file:
                # Görüntüyü API'ye gönder
                files = {'file': (filename, img_file, 'image/jpeg')} 
                
                response = requests.post(api_url, files=files)
                
                if response.status_code == 200:
                    result = response.json()
                    
                    # API'nin "success" dönüp dönmediğini kontrol et
                    if result.get("success"):
                        # cobb_angle değeri "data" objesinin içinde geliyor
                        predicted_angle = float(result["data"].get("cobb_angle", 0)) 
                        
                        # Hata hesaplamaları
                        error = abs(predicted_angle - true_angle)
                        squared_error = error ** 2 
                        
                        total_error += error
                        total_squared_error += squared_error 
                        successful_tests += 1
                        
                        print(f"{filename:<15} | {true_angle:>9.2f}°   | {predicted_angle:>9.2f}°   | {error:>8.2f}°")
                    else:
                        print(f"{filename:<15} | API ANALİZ HATASI: {result.get('error')}")
                else:
                    print(f"{filename:<15} | SUNUCU HATASI: {response.status_code}")
                    
        except Exception as e:
            print(f"{filename:<15} | BAĞLANTI/KOD HATASI: {str(e)}")
            
    # Sonuç Raporu
    print("-" * 60)
    if successful_tests > 0:
        mae = total_error / successful_tests
        rmse = math.sqrt(total_squared_error / successful_tests) # RMSE hesaplaması
        
        print(f"BAŞARIYLA TEST EDİLEN GÖRÜNTÜ : {successful_tests}")
        print(f"ORTALAMA MUTLAK HATA (MAE)    : {mae:.2f}°")
        print(f"KÖK ORTALAMA KARE HATA (RMSE) : {rmse:.2f}°")
        print("Not: Tıbbi ölçümlerde ±5 dereceye kadar olan MAE kabul edilebilir bir sapmadır.")
    else:
        print("Hiçbir test başarıyla tamamlanamadı. API'nin açık olduğundan emin olun.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cobb açısı API değerlendirmesi")
    parser.add_argument("--images", required=True, help="Test görüntülerinin klasörü")
    parser.add_argument("--labels", required=True, help="Referans açıların bulunduğu metin dosyası")
    parser.add_argument("--url", default="http://127.0.0.1:5000/api/analyze")
    args = parser.parse_args()
    run_test(args.url, args.images, args.labels)
