# ai_engine.py
import logging
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageOps 
from ultralytics import YOLO

from preprocessing import prepare_for_model, encode_result_image

logger = logging.getLogger(__name__)

WEIGHTS_DIR = Path(__file__).resolve().parent / "weights"
UNET_PATH = WEIGHTS_DIR / "multitask_unet_pc_latest.pth"
YOLO_PATH = WEIGHTS_DIR / "best.pt"
NUM_KEYPOINTS = 68 
DEVICE = "cpu"

# ==============================================================================
# 1. YAPAY ZEKA MODELLERİNİ YÜKLE
# ==============================================================================
try:
    yolo_model = YOLO(str(YOLO_PATH))
    logger.info("YOLOv8 modeli yüklendi")
except Exception as e:
    logger.error("YOLOv8 modeli yüklenemedi: %s", e)
    yolo_model = None

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.conv(x)

class MultiTaskUNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, n_keypoints=68):
        super().__init__()
        self.d1 = DoubleConv(in_channels, 64); self.pool1 = nn.MaxPool2d(2, 2)
        self.d2 = DoubleConv(64, 128); self.pool2 = nn.MaxPool2d(2, 2)
        self.d3 = DoubleConv(128, 256); self.pool3 = nn.MaxPool2d(2, 2)
        self.d4 = DoubleConv(256, 512); self.pool4 = nn.MaxPool2d(2, 2)
        self.bottleneck = DoubleConv(512, 1024)
        self.up1 = nn.ConvTranspose2d(1024, 512, 2, 2); self.u1 = DoubleConv(1024, 512)
        self.up2 = nn.ConvTranspose2d(512, 256, 2, 2); self.u2 = DoubleConv(512, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, 2, 2); self.u3 = DoubleConv(256, 128)
        self.up4 = nn.ConvTranspose2d(128, 64, 2, 2); self.u4 = DoubleConv(128, 64)
        self.final_conv = nn.Conv2d(64, out_channels, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc_landmarks = nn.Sequential(
            nn.Flatten(), nn.Linear(1024, 512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, n_keypoints * 2)
        )
    def forward(self, x):
        x1 = self.d1(x); p1 = self.pool1(x1)
        x2 = self.d2(p1); p2 = self.pool2(x2)
        x3 = self.d3(p2); p3 = self.pool3(x3)
        x4 = self.d4(p3); p4 = self.pool4(x4)
        b = self.bottleneck(p4)
        d1 = self.u1(torch.cat([x4, self.up1(b)], dim=1))
        d2 = self.u2(torch.cat([x3, self.up2(d1)], dim=1))
        d3 = self.u3(torch.cat([x2, self.up3(d2)], dim=1))
        d4 = self.u4(torch.cat([x1, self.up4(d3)], dim=1))
        return self.final_conv(d4), self.fc_landmarks(self.avg_pool(b))

unet_model = MultiTaskUNet(n_keypoints=NUM_KEYPOINTS).to(DEVICE)
unet_model.eval()
unet_ready = False
try:
    checkpoint = torch.load(UNET_PATH, map_location=DEVICE)
    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        unet_model.load_state_dict(checkpoint['state_dict'])
    else:
        unet_model.load_state_dict(checkpoint)
    unet_ready = True
    logger.info("U-Net modeli yüklendi")
except Exception as e:
    logger.error("U-Net modeli yüklenemedi: %s", e)

# ==============================================================================
# 2. AÇI HESAPLAMA (COBB AÇISI)
# ==============================================================================
def calculate_cobb_from_mask_contours(mask_numpy, orig_h, orig_w):
    mask_uint8 = (mask_numpy * 255).astype(np.uint8)
    kernel = np.ones((3,3), np.uint8)
    mask_cleaned = cv2.morphologyEx(mask_uint8, cv2.MORPH_OPEN, kernel, iterations=1)
    contours, _ = cv2.findContours(mask_cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    vertebrae_data = [] 
    vis_boxes = [] 
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 200: continue 

        rect = cv2.minAreaRect(cnt)
        box = cv2.boxPoints(rect)
        box = np.int32(box)
        
        v1 = box[1] - box[0]
        v2 = box[2] - box[1]

        ang1 = np.degrees(np.arctan2(v1[1], v1[0]))
        ang2 = np.degrees(np.arctan2(v2[1], v2[0]))

        def normalize_angle(a):
            while a <= -90: a += 180
            while a > 90: a -= 180
            return a

        ang1 = normalize_angle(ang1)
        ang2 = normalize_angle(ang2)

        if abs(ang1) < abs(ang2):
            tilt_angle = ang1
        else:
            tilt_angle = ang2
            
        vis_boxes.append(box)
        vertebrae_data.append({'angle': tilt_angle, 'center': rect[0], 'box': box})

    if not vertebrae_data: return 0.0, None, []

    max_v = max(vertebrae_data, key=lambda x: x['angle'])
    min_v = min(vertebrae_data, key=lambda x: x['angle'])
    
    cobb_angle = abs(max_v['angle'] - min_v['angle'])
    if cobb_angle > 90:
        cobb_angle = 180 - cobb_angle
    
    def get_line_coords(center, angle_deg, length=400):
        cx, cy = center
        angle_rad = np.radians(angle_deg) 
        dx = length * np.cos(angle_rad)
        dy = length * np.sin(angle_rad)
        return (int(cx - dx), int(cy - dy)), (int(cx + dx), int(cy + dy))

    vis_lines = {
        'top_line': get_line_coords(max_v['center'], max_v['angle']),
        'bottom_line': get_line_coords(min_v['center'], min_v['angle'])
    }
    
    return float(cobb_angle), vis_lines, vis_boxes

# ==============================================================================
# 3. HİZALAMA (en-boy oranını koruyarak döndürür)
# ==============================================================================
def safe_medical_align(image):
    if image is None or image.size == 0: return image

    # 1. Parlaklık tespiti
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 2. Kemiklerin olduğu tüm beyaz piksellerin koordinatlarını al
    coords = cv2.findNonZero(thresh)
    if coords is None: return image

    # 3. Bu piksellerin genel eksenini (eğimini) bul
    rect = cv2.minAreaRect(coords)
    (center, (w, h), angle) = rect

    # OpenCV açı düzeltmesi (Dikey eksene göre)
    if w < h: tilt_angle = angle
    else: tilt_angle = angle - 90

    # Açıyı -90 ile +90 arasına sıkıştır
    while tilt_angle <= -90: tilt_angle += 180
    while tilt_angle > 90: tilt_angle -= 180

    if abs(tilt_angle) < 2 or abs(tilt_angle) > 45: 
        return image

    logger.info("Eğiklik düzeltiliyor: %.2f derece", tilt_angle)

    (h_img, w_img) = image.shape[:2]
    center_img = (w_img // 2, h_img // 2)
    M = cv2.getRotationMatrix2D(center_img, tilt_angle, 1.0)

    cos = np.abs(M[0, 0])
    sin = np.abs(M[0, 1])
    new_w = int((h_img * sin) + (w_img * cos))
    new_h = int((h_img * cos) + (w_img * sin))
    
    M[0, 2] += (new_w / 2) - center_img[0]
    M[1, 2] += (new_h / 2) - center_img[1]

    aligned_img = cv2.warpAffine(image, M, (new_w, new_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0))

    gray_aligned = cv2.cvtColor(aligned_img, cv2.COLOR_BGR2GRAY)
    _, thresh_aligned = cv2.threshold(gray_aligned, 5, 255, cv2.THRESH_BINARY)
    
    final_coords = cv2.findNonZero(thresh_aligned)
    if final_coords is not None:
        fx, fy, fw, fh = cv2.boundingRect(final_coords)
        return aligned_img[fy:fy+fh, fx:fx+fw]

    return aligned_img

# ==============================================================================
# 4. BAŞ AŞAĞI GÖRÜNTÜ KONTROLÜ
# ==============================================================================
def check_and_fix_orientation(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    h, w = gray.shape
    
    # Üst %30 ve Alt %30'luk kısımları al
    top_region = gray[0:int(h*0.3), :]
    bottom_region = gray[int(h*0.7):h, :]
    
    # Ortalama parlaklıklarını hesapla
    mean_top = np.mean(top_region)
    mean_bottom = np.mean(bottom_region)
    
    logger.debug("Yön analizi: üst %.1f, alt %.1f", mean_top, mean_bottom)
    
    # Eğer üst kısım alt kısımdan bariz şekilde daha parlaksa (leğen kemiği üstte kalmışsa)
    if mean_top > (mean_bottom * 1.05):
        logger.info("Görüntü baş aşağı, 180 derece çevriliyor")
        return cv2.rotate(img, cv2.ROTATE_180)
        
    return img

# ==============================================================================
# 5. ANA ANALİZ FONKSİYONU
# ==============================================================================
def analyze_spine_image(file_stream, apply_yolo=True):
    
    # Ağırlıklar yüklenmediyse rastgele değerlerle sonuç üretme
    if not unet_ready:
        logger.error("U-Net ağırlıkları yok, analiz yapılamıyor")
        return None, None, "0.00", None

    file_stream.seek(0)
    
    # --- GÖRÜNTÜYÜ YÜKLE ---
    try:
        pil_image = Image.open(file_stream)
        pil_image = ImageOps.exif_transpose(pil_image) 
        pil_image = pil_image.convert('RGB')
        
        open_cv_image = np.array(pil_image)
        img = open_cv_image[:, :, ::-1].copy() 
    except Exception as e:
        logger.warning("Görüntü okunamadı: %s", e)
        return None, None, "0.00", None

    # --- ANALİZ ---
    try:
        # 0. YATAY FOTOĞRAFI DİK HALE GETİR
        h_orig, w_orig = img.shape[:2]
        if w_orig > h_orig:
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)

        # 1. YOLO İLE KIRP VE GÜVENLİ HİZALA
        if apply_yolo and yolo_model is not None:
            results = yolo_model.predict(source=img, conf=0.25, verbose=False)
            
            if len(results[0].boxes) > 0:
                kutu = results[0].boxes[0].xyxy[0].cpu().numpy()
                x1, y1, x2, y2 = map(int, kutu)
                
                # YOLO'nun ilk kaba kesimi
                img = img[y1:y2, x1:x2] 
                
                # Eğikliği düzelt
                img = safe_medical_align(img)
        
        # Baş aşağı duran görüntüyü düzelt
        img = check_and_fix_orientation(img)

        # 2. U-NET İŞLEMLERİ
        img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img_gray = clahe.apply(img_gray)
        
        orig_h, orig_w = img_gray.shape

        tensor_img = prepare_for_model(img_gray)
        tensor_img = tensor_img.unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            pred_mask, _ = unet_model(tensor_img)
            pred_mask = torch.sigmoid(pred_mask)
            pred_mask = (pred_mask > 0.5).float().squeeze().cpu().numpy()

        full_size_mask = cv2.resize(pred_mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
        
        mask_visual = (full_size_mask * 255).astype(np.uint8)
        mask_visual_bgr = cv2.cvtColor(mask_visual, cv2.COLOR_GRAY2BGR)

        angle, lines, boxes = calculate_cobb_from_mask_contours(full_size_mask, orig_h, orig_w)

        # 3. GÖRSELLEŞTİRME VE ÇİZİMLER
        result_img = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
        
        overlay = result_img.copy()
        overlay[full_size_mask == 1] = (0, 255, 0)
        cv2.addWeighted(overlay, 0.3, result_img, 0.7, 0, result_img)
        
        for box in boxes:
            cv2.drawContours(result_img, [box], 0, (0, 255, 255), 1)

        if lines:
            p1_t, p2_t = lines['top_line']
            cv2.line(result_img, p1_t, p2_t, (0, 0, 255), 4)
            p1_b, p2_b = lines['bottom_line']
            cv2.line(result_img, p1_b, p2_b, (255, 0, 0), 4)

        raw_img_bgr = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)

        def resize_for_mobile(image, max_dim=800):
            h, w = image.shape[:2]
            if max(h, w) > max_dim:
                scale = max_dim / max(h, w)
                return cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            return image

        result_img_mobile = resize_for_mobile(result_img)
        mask_visual_mobile = resize_for_mobile(mask_visual_bgr)
        raw_img_mobile = resize_for_mobile(raw_img_bgr)
        
        final_base64 = encode_result_image(result_img_mobile) 
        mask_base64 = encode_result_image(mask_visual_mobile)
        preprocessed_base64 = encode_result_image(raw_img_mobile)

        return final_base64, preprocessed_base64, f"{angle:.2f}", mask_base64

    except Exception:
        logger.exception("Analiz başarısız")
        return None, None, "0.00", None
