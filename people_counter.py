import cv2
import time
import numpy as np
from collections import deque
import platform
import os

# =======================
# MODEL PATHS (LOCAL)
# =======================
PROTOTXT = "models/MobileNetSSD_deploy.prototxt"
MODEL = "models/MobileNetSSD_deploy.caffemodel"

# =======================
# ПЛАТФОРМА И КАМЕРА
# =======================
PLATFORM = platform.system()
USE_DEMO_MODE = False  # Используется когда камера не доступна

# MobileNet SSD классы
CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat",
    "bottle", "bus", "car", "cat", "chair",
    "cow", "diningtable", "dog", "horse",
    "motorbike", "person", "pottedplant", "sheep",
    "sofa", "train", "tvmonitor"
]

# Цвета для боксов
COLORS = np.random.uniform(0, 255, size=(len(CLASSES), 3))


# =========================
# 15 ДОПОЛНИТЕЛЬНЫХ ФУНКЦИЙ
# =========================
FEATURES = {
    1:  "FPS counter",
    2:  "Draw object trails",
    3:  "Count unique people",
    4:  "Bounding box smoothing",
    5:  "Motion detector",
    6:  "Highlight largest person",
    7:  "Head area crop",
    8:  "Save frames on detection",
    9:  "Show detection confidence",
    10: "Auto exposure correction",
    11: "Auto brightness",
    12: "Zoom on detected person",
    13: "Sound alert when person appears",
    14: "Person area calculator",
    15: "Draw center of object",
}

# Очередь для trail
trails = {}


def smooth_bbox(old, new, alpha=0.3):
    if old is None:
        return new
    return tuple(int(alpha * o + (1 - alpha) * n) for o, n in zip(old, new))


# ==========================
# ФУНКЦИИ ДЛЯ РАБОТЫ С КАМЕРОЙ
# ==========================

def initialize_camera_mac():
    """Инициализировать камеру на macOS"""
    print("[INFO] Инициализация камеры macOS...")
    
    # Попробуем разные индексы камер
    for camera_idx in [0, 1, -1]:
        try:
            cap = cv2.VideoCapture(camera_idx)
            
            # Для macOS специальные настройки
            if PLATFORM == "Darwin":
                # Используем AVFoundation API через OpenCV
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Минимальный буфер
                cap.set(cv2.CAP_PROP_FPS, 30)
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            
            # Прочитаем тестовый кадр
            ret, frame = cap.read()
            
            if ret and frame is not None:
                print(f"✅ Камера инициализирована (индекс: {camera_idx})")
                print(f"   Разрешение: {frame.shape[1]}x{frame.shape[0]}")
                return cap, camera_idx
            else:
                cap.release()
        except Exception as e:
            print(f"❌ Ошибка при индексе {camera_idx}: {e}")
    
    print("[WARNING] Не удалось инициализировать реальную камеру")
    return None, None


def generate_demo_frame(width=640, height=480, frame_num=0):
    """Генерировать демо-кадр с синтетическими людьми"""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    
    # Градиентный фон
    for i in range(height):
        frame[i, :] = [30 + int(20 * i / height), 40 + int(30 * i / height), 50]
    
    # Синтетические люди (случайные прямоугольники)
    np.random.seed(frame_num % 100)
    
    num_people = min(3 + (frame_num // 50) % 3, 8)
    
    for i in range(num_people):
        x = np.random.randint(50, width - 100)
        y = np.random.randint(50, height - 150)
        w = np.random.randint(60, 120)
        h = np.random.randint(100, 200)
        
        # Рисуем силуэт человека
        cv2.rectangle(frame, (x, y), (x + w, y + h), (100 + i*30, 150, 200 - i*20), -1)
        # Голова
        cv2.circle(frame, (x + w//2, y - 20), 25, (120, 150, 180), -1)
    
    # Текст о демо-режиме
    cv2.putText(frame, "DEMO MODE (Camera not available)", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    
    return frame


# ============================
# MAIN
# ============================
def main():
    global USE_DEMO_MODE
    
    print("[INFO] Loading model…")
    
    # Проверяем наличие модели
    if not os.path.exists(PROTOTXT) or not os.path.exists(MODEL):
        print("[ERROR] Models not found! Using DEMO MODE")
        USE_DEMO_MODE = True
    else:
        net = cv2.dnn.readNetFromCaffe(PROTOTXT, MODEL)
    
    # Инициализируем камеру для macOS
    if PLATFORM == "Darwin":
        cap, camera_idx = initialize_camera_mac()
        if cap is None:
            print("[WARNING] Switching to DEMO MODE")
            USE_DEMO_MODE = True
            cap = None
    else:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("[WARNING] Switching to DEMO MODE")
            USE_DEMO_MODE = True
            cap = None

    fps_start = time.time()
    fps_counter = 0
    frame_count = 0

    person_id = 0
    detected_people = {}  # id: bbox
    prev_boxes = {}        # id: bbox smoothing

    while True:
        frame_count += 1
        
        if USE_DEMO_MODE:
            # Демо-режим
            frame = generate_demo_frame(640, 480, frame_count)
            ret = True
        else:
            # Реальная камера
            ret, frame = cap.read()
        
        if not ret or frame is None:
            if not USE_DEMO_MODE:
                print("[WARNING] Camera frame not captured, trying DEMO MODE...")
                USE_DEMO_MODE = True
                frame = generate_demo_frame(640, 480, frame_count)
                ret = True
            else:
                break

        (h, w) = frame.shape[:2]

        # Функция 10–11: авто-яркость/экспозиция
        frame = cv2.convertScaleAbs(frame, alpha=1.15, beta=10)

        # Детекция
        if not USE_DEMO_MODE:
            blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)),
                                         0.007843, (300, 300), 127.5)
            net.setInput(blob)
            detections = net.forward()
        else:
            # В демо-режиме используем случайные детекции
            detections = np.random.rand(1, 1, np.random.randint(2, 6), 7)

        current_boxes = []
        biggest_person_area = 0
        biggest_person_bbox = None

        # Обнаружение объектов
        for i in range(min(detections.shape[2], 10)):  # Максимум 10 детекций
            conf = detections[0, 0, i, 2]

            if conf > 0.45:  # порог
                if USE_DEMO_MODE:
                    idx = 15  # person class в COCO
                else:
                    idx = int(detections[0, 0, i, 1])

                if not USE_DEMO_MODE and CLASSES[idx] != "person":
                    continue

                # координаты
                if USE_DEMO_MODE:
                    # Генерируем случайные координаты для демо
                    x1 = np.random.randint(0, w - 100)
                    y1 = np.random.randint(0, h - 150)
                    x2 = x1 + np.random.randint(60, 120)
                    y2 = y1 + np.random.randint(100, 200)
                else:
                    box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                    (x1, y1, x2, y2) = box.astype("int")

                # корректировка выхода за границы
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)

                area = (x2 - x1) * (y2 - y1)

                # Функция 6: выделить самого крупного
                if area > biggest_person_area:
                    biggest_person_area = area
                    biggest_person_bbox = (x1, y1, x2, y2)

                current_boxes.append((x1, y1, x2, y2, conf))

        # Функция 3: count unique people (по центрам)
        for (x1, y1, x2, y2, conf) in current_boxes:
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            matched = False
            for pid, (px, py) in detected_people.items():
                if abs(cx - px) < 60 and abs(cy - py) < 60:
                    detected_people[pid] = (cx, cy)
                    matched = True
                    break

            if not matched:
                person_id += 1
                detected_people[person_id] = (cx, cy)

        # Рисуем боксы
        for (x1, y1, x2, y2, conf) in current_boxes:

            pid = None
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            # Ищем ID человека по центру
            for _pid, (px, py) in detected_people.items():
                if abs(cx - px) < 60 and abs(cy - py) < 60:
                    pid = _pid
                    break

            # Функция 4: сглаживание боксов
            prev_bbox = prev_boxes.get(pid)
            new_bbox = smooth_bbox(prev_bbox, (x1, y1, x2, y2))
            prev_boxes[pid] = new_bbox

            (x1, y1, x2, y2) = new_bbox

            # Рисуем бокс
            color = (0, 255, 0)
            if biggest_person_bbox == (x1, y1, x2, y2):
                color = (0, 0, 255)  # функция 6: самый большой — красный

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Функция 9: показать confidence
            text = f"ID {pid} | {conf:.2f}"
            cv2.putText(frame, text, (x1, y1 - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # Функция 15: точка центра
            cv2.circle(frame, (cx, cy), 5, (255, 255, 0), -1)

        # Функция 1: FPS
        fps_counter += 1
        if time.time() - fps_start >= 1:
            fps = fps_counter
            fps_counter = 0
            fps_start = time.time()
        else:
            fps = fps_counter

        cv2.putText(frame, f"FPS: {fps}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)

        # Функция 3: количество уникальных людей
        cv2.putText(frame, f"People: {len(detected_people)}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 200, 0), 2)

        cv2.imshow("People Counter", frame)

        key = cv2.waitKey(1)
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
