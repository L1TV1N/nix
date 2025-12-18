from flask import Flask, render_template, Response, jsonify, request
import cv2
import time
import numpy as np
from collections import deque
import threading
import json
import os
from datetime import datetime
import base64
import logging
import platform

# Импорт модулей НИКС
from heatmap import HeatmapGenerator, RiskZoneDetector, InteractiveHeatmapUI
from predictor import LoadPredictor, SeasonalPredictor, RecommendationEngine

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# =======================
# MODEL PATHS (LOCAL)
# =======================
PROTOTXT = "models/MobileNetSSD_deploy.prototxt"
MODEL = "models/MobileNetSSD_deploy.caffemodel"

# =======================
# ПЛАТФОРМА И РЕЖИМЫ
# =======================
PLATFORM = platform.system()
DEMO_MODE = False  # Включится если камера не доступна


def generate_demo_frame(frame_num=0, width=640, height=480):
    """Генерировать демо-кадр с синтетическими людьми для тестирования"""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    
    # Градиентный фон
    for i in range(height):
        frame[i, :] = [30 + int(20 * i / height), 40 + int(30 * i / height), 50]
    
    # Синтетические люди (случайные прямоугольники)
    np.random.seed(frame_num % 100)
    num_people = min(2 + (frame_num // 50) % 4, 8)
    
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
    cv2.putText(frame, "DEMO MODE", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    
    return frame


# MobileNet SSD классы
CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat",
    "bottle", "bus", "car", "cat", "chair",
    "cow", "diningtable", "dog", "horse",
    "motorbike", "person", "pottedplant", "sheep",
    "sofa", "train", "tvmonitor"
]


# Глобальные переменные для состояния системы
class DetectionSystem:
    def __init__(self):
        self.camera = None
        self.net = None
        self.is_running = False
        self.current_frame = None
        self.frame_lock = threading.Lock()
        self.detected_people = {}
        self.person_id = 0
        self.fps = 0
        self.total_detections = 0
        self.active_features = {
            1: True,  # FPS counter
            2: True,  # Draw object trails
            3: True,  # Count unique people
            4: True,  # Bounding box smoothing
            5: False,  # Motion detector
            6: True,  # Highlight largest person
            7: False,  # Head area crop
            8: False,  # Save frames on detection
            9: True,  # Show detection confidence
            10: True,  # Auto exposure correction
            11: True,  # Auto brightness
            12: False,  # Zoom on detected person
            13: False,  # Sound alert when person appears
            14: True,  # Person area calculator
            15: True  # Draw center of object
        }
        self.snapshot_buffer = []
        self.trails = {}
        self.prev_boxes = {}
        self.detection_thread = None
        self.camera_source = 0  # По умолчанию первая камера

        # Опции для камеры
        self.camera_options = [
            {"id": 0, "name": "Встроенная камера Mac"},
            {"id": 1, "name": "Внешняя камера 1"},
            {"id": 2, "name": "Внешняя камера 2"},
            {"id": "iphone", "name": "iPhone (по Wi-Fi)"}
        ]

        # Статистика
        self.session_start_time = time.time()
        self.max_people = 0
        self.total_people_history = []
        self.feature_descriptions = {
            1: "Показывать FPS",
            2: "Показывать треки объектов",
            3: "Счетчик уникальных людей",
            4: "Сглаживание боксов",
            5: "Детектор движения",
            6: "Выделять самого крупного человека",
            7: "Обрезать область головы",
            8: "Сохранять кадры при детекции",
            9: "Показывать уверенность детекции",
            10: "Авто-коррекция экспозиции",
            11: "Авто-яркость",
            12: "Приближение на обнаруженного человека",
            13: "Звуковой сигнал при появлении человека",
            14: "Калькулятор площади человека",
            15: "Рисовать центр объекта"
        }

        # Настройки для iPhone
        self.iphone_ip = "192.168.1.100"  # Измените на IP вашего iPhone
        self.iphone_port = 8080

        # ==================
        # НИКС компоненты
        # ==================
        self.heatmap_generator = None
        self.risk_zone_detector = None
        self.heatmap_ui = None
        self.load_predictor = LoadPredictor()
        self.seasonal_predictor = SeasonalPredictor()
        
        # Флаг для включения/выключения компонентов НИКС
        self.enable_heatmap = True
        self.enable_prediction = True
        self.enable_risk_detection = True
        self.heatmap_frame = None
        self.heatmap_frame_lock = threading.Lock()

        # Загрузка модели
        self.load_model()

    def load_model(self):
        """Загрузка модели детекции"""
        try:
            if os.path.exists(PROTOTXT) and os.path.exists(MODEL):
                self.net = cv2.dnn.readNetFromCaffe(PROTOTXT, MODEL)
                logger.info("Модель успешно загружена")
                return True
            else:
                logger.error(f"Файлы модели не найдены: {PROTOTXT}, {MODEL}")
                return False
        except Exception as e:
            logger.error(f"Ошибка при загрузке модели: {e}")
            return False
    
    def initialize_heatmap(self, frame_width, frame_height):
        """Инициализировать компоненты тепловой карты"""
        if frame_width > 0 and frame_height > 0:
            self.heatmap_generator = HeatmapGenerator(frame_width, frame_height, grid_size=32)
            self.risk_zone_detector = RiskZoneDetector(frame_width, frame_height)
            self.heatmap_ui = InteractiveHeatmapUI(self.heatmap_generator)
            logger.info(f"Компоненты НИКС инициализированы: {frame_width}x{frame_height}")


detection_system = DetectionSystem()


def smooth_bbox(old, new, alpha=0.3):
    if old is None:
        return new
    return tuple(int(alpha * o + (1 - alpha) * n) for o, n in zip(old, new))


def initialize_camera():
    """Инициализация камеры с поддержкой iPhone и macOS-специфичной инициализации"""
    global DEMO_MODE
    
    try:
        if detection_system.camera is not None:
            detection_system.camera.release()

        camera_source = detection_system.camera_source

        # Проверяем, это номер камеры или URL
        if isinstance(camera_source, int) or (isinstance(camera_source, str) and camera_source.isdigit()):
            # Это локальная камера
            camera_id = int(camera_source)
            logger.info(f"Попытка подключения к камере {camera_id} на {PLATFORM}")
            
            # Специальная инициализация для macOS
            if PLATFORM == "Darwin":
                logger.info("Используется macOS - специальная инициализация AVFoundation")
                # Пробуем разные индексы для разных Mac-моделей
                for idx in [camera_id, 1, -1] if camera_id == 0 else [camera_id, 0, 1, -1]:
                    detection_system.camera = cv2.VideoCapture(idx)
                    detection_system.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    detection_system.camera.set(cv2.CAP_PROP_FPS, 30)
                    detection_system.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    detection_system.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    
                    # Проверяем, работает ли эта камера
                    if detection_system.camera.isOpened():
                        ret, test_frame = detection_system.camera.read()
                        if ret and test_frame is not None:
                            logger.info(f"✓ Камера успешно инициализирована на индексе {idx}")
                            return True
                    detection_system.camera.release()
                    detection_system.camera = None
                
                # Если ни одна камера не сработала, используем демо-режим
                logger.warning("Не удалось инициализировать камеру на macOS. Переходим в DEMO MODE")
                DEMO_MODE = True
                return True
            else:
                # На других платформах стандартная инициализация
                detection_system.camera = cv2.VideoCapture(camera_id)
                detection_system.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                detection_system.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                detection_system.camera.set(cv2.CAP_PROP_FPS, 30)
                detection_system.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        elif camera_source == "iphone":
            # Камера iPhone через Wi-Fi
            # Используем приложение типа IP Webcam или Camo
            url = f"http://{detection_system.iphone_ip}:{detection_system.iphone_port}/video"
            logger.info(f"Попытка подключения к iPhone: {url}")
            detection_system.camera = cv2.VideoCapture(url)

        elif camera_source.startswith(('http://', 'https://', 'rtsp://')):
            # Прямой URL поток
            logger.info(f"Подключение к видеопотоку: {camera_source}")
            detection_system.camera = cv2.VideoCapture(camera_source)

        else:
            logger.error(f"Неверный источник камеры: {camera_source}")
            return False

        # Проверка подключения (для не-macOS и не-демо режимов)
        if not DEMO_MODE:
            if not detection_system.camera.isOpened():
                logger.error("Не удалось открыть камеру")
                return False

            # Тестовый кадр
            ret, frame = detection_system.camera.read()
            if not ret:
                logger.error("Не удалось получить кадр с камеры")
                detection_system.camera.release()
                detection_system.camera = None
                return False

            logger.info(f"Камера успешно подключена. Размер кадра: {frame.shape}")
        
        return True

    except Exception as e:
        logger.error(f"Ошибка инициализации камеры: {e}")
        if detection_system.camera is not None:
            try:
                detection_system.camera.release()
            except:
                pass
            detection_system.camera = None
        DEMO_MODE = True
        logger.warning("Включен DEMO MODE из-за ошибки инициализации")
        return True


def get_available_cameras():
    """Поиск доступных камер"""
    available_cameras = []
    for i in range(0, 5):  # Проверяем первые 5 камер
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                available_cameras.append({
                    "id": i,
                    "name": f"Камера {i}"
                })
            cap.release()
    return available_cameras


def detection_loop():
    """Основной цикл детекции"""
    global DEMO_MODE
    
    fps_start = time.time()
    fps_counter = 0
    frame_count = 0
    failed_frames = 0
    
    # Инициализация компонентов НИКС
    heatmap_initialized = False

    while detection_system.is_running and failed_frames < 30:
        try:
            # Чтение кадра (реального или демо)
            if DEMO_MODE:
                ret = True
                frame = generate_demo_frame(frame_count, width=640, height=480)
            else:
                ret, frame = detection_system.camera.read()
            
            if not ret:
                logger.warning("Не удалось получить кадр с камеры")
                failed_frames += 1
                # Если реальная камера не работает, переходим в демо-режим
                if not DEMO_MODE:
                    logger.info("Переходим в DEMO MODE")
                    DEMO_MODE = True
                    ret = True
                    frame = generate_demo_frame(frame_count, width=640, height=480)
                else:
                    time.sleep(0.1)
                    continue

            failed_frames = 0
            (h, w) = frame.shape[:2]
            
            # Инициализировать тепловую карту при первом кадре
            if not heatmap_initialized and detection_system.enable_heatmap:
                detection_system.initialize_heatmap(w, h)
                heatmap_initialized = True

            # Применение фильтров
            if detection_system.active_features[10] or detection_system.active_features[11]:
                frame = cv2.convertScaleAbs(frame, alpha=1.15, beta=10)

            # Детекция
            blob = cv2.dnn.blobFromImage(
                cv2.resize(frame, (300, 300)),
                0.007843, (300, 300), 127.5
            )

            if DEMO_MODE:
                # В демо-режиме генерируем синтетические детекции
                # (они уже в кадре нарисованы, но нужны для обработки)
                detections = np.zeros((1, 1, 5, 7))  # Синтетические детекции
                
                # Создаем синтетические детекции на основе синтетических людей
                np.random.seed(frame_count % 100)
                num_people = min(2 + (frame_count // 50) % 4, 5)
                
                for i in range(num_people):
                    if i < 5:
                        # Случайные координаты
                        x1_norm = np.random.uniform(0.08, 0.84)
                        y1_norm = np.random.uniform(0.08, 0.68)
                        x2_norm = x1_norm + np.random.uniform(0.10, 0.20)
                        y2_norm = y1_norm + np.random.uniform(0.15, 0.35)
                        
                        detections[0, 0, i, 0] = 0  # batch index
                        detections[0, 0, i, 1] = 15  # class ID for "person"
                        detections[0, 0, i, 2] = np.random.uniform(0.6, 0.98)  # confidence
                        detections[0, 0, i, 3] = max(0, x1_norm)
                        detections[0, 0, i, 4] = max(0, y1_norm)
                        detections[0, 0, i, 5] = min(1, x2_norm)
                        detections[0, 0, i, 6] = min(1, y2_norm)
            elif detection_system.net:
                detection_system.net.setInput(blob)
                detections = detection_system.net.forward()
            else:
                detections = np.zeros((1, 1, 0, 7))  # Пустые детекции

            current_boxes = []
            biggest_person_area = 0
            biggest_person_bbox = None

            # Обнаружение объектов
            for i in range(detections.shape[2]):
                conf = detections[0, 0, i, 2]

                if conf > 0.45:  # порог
                    idx = int(detections[0, 0, i, 1])

                    if CLASSES[idx] != "person":
                        continue

                    # координаты
                    box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                    (x1, y1, x2, y2) = box.astype("int")

                    # корректировка выхода за границы
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w, x2), min(h, y2)

                    area = (x2 - x1) * (y2 - y1)

                    if area > 1000:  # Минимальная площадь
                        current_boxes.append((x1, y1, x2, y2, conf, area))

                        # Самый крупный человек
                        if detection_system.active_features[6] and area > biggest_person_area:
                            biggest_person_area = area
                            biggest_person_bbox = (x1, y1, x2, y2)

            # Обновление счетчика уникальных людей
            temp_detected = {}
            for (x1, y1, x2, y2, conf, area) in current_boxes:
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                matched = False
                for pid, (px, py) in detection_system.detected_people.items():
                    if abs(cx - px) < 60 and abs(cy - py) < 60:
                        temp_detected[pid] = (cx, cy)
                        matched = True
                        break

                if not matched:
                    detection_system.person_id += 1
                    temp_detected[detection_system.person_id] = (cx, cy)

            detection_system.detected_people = temp_detected

            # Обновление статистики
            if len(detection_system.detected_people) > detection_system.max_people:
                detection_system.max_people = len(detection_system.detected_people)
            
            # ==================
            # НИКС - Обновление тепловой карты
            # ==================
            if detection_system.enable_heatmap and detection_system.heatmap_generator:
                for (x1, y1, x2, y2, conf, area) in current_boxes:
                    cx = (x1 + x2) // 2
                    cy = (y1 + y2) // 2
                    
                    # Найти ID человека
                    for pid, (px, py) in detection_system.detected_people.items():
                        if abs(cx - px) < 60 and abs(cy - py) < 60:
                            detection_system.heatmap_generator.add_detection(
                                pid, (x1, y1, x2, y2), (cx, cy)
                            )
                            break
                
                # Обновить тепловую карту с затуханием
                detection_system.heatmap_generator.update_heatmap()
            
            # ==================
            # НИКС - Прогнозирование
            # ==================
            if detection_system.enable_prediction:
                current_people = len(detection_system.detected_people)
                congestion = 0
                if detection_system.heatmap_generator:
                    congestion = detection_system.heatmap_generator.get_congestion_level()
                
                detection_system.load_predictor.add_measurement(
                    current_people, congestion
                )

            # Рисование боксов и дополнительных элементов
            display_frame = frame.copy()

            for (x1, y1, x2, y2, conf, area) in current_boxes:
                pid = None
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                # Поиск ID человека
                for _pid, (px, py) in detection_system.detected_people.items():
                    if abs(cx - px) < 60 and abs(cy - py) < 60:
                        pid = _pid
                        break

                # Сглаживание боксов
                if detection_system.active_features[4]:
                    prev_bbox = detection_system.prev_boxes.get(pid)
                    new_bbox = smooth_bbox(prev_bbox, (x1, y1, x2, y2))
                    detection_system.prev_boxes[pid] = new_bbox
                    (x1, y1, x2, y2) = new_bbox
                    cx = (x1 + x2) // 2
                    cy = (y1 + y2) // 2

                # Выбор цвета
                color = (0, 255, 0)  # Зеленый
                if detection_system.active_features[6] and (x1, y1, x2, y2) == biggest_person_bbox:
                    color = (0, 0, 255)  # Красный для самого крупного

                # Рисование бокса
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, 2)

                # Текст с confidence
                if detection_system.active_features[9]:
                    text = f"ID {pid} | {conf:.2f}"
                    cv2.putText(display_frame, text, (x1, y1 - 7),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                # Центр объекта
                if detection_system.active_features[15]:
                    cv2.circle(display_frame, (cx, cy), 5, (255, 255, 0), -1)

                # Площадь
                if detection_system.active_features[14]:
                    area_text = f"Area: {area}"
                    cv2.putText(display_frame, area_text, (x1, y2 + 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

                # Треки
                if detection_system.active_features[2]:
                    if pid not in detection_system.trails:
                        detection_system.trails[pid] = deque(maxlen=20)
                    detection_system.trails[pid].append((cx, cy))

                    # Рисование треков
                    points = list(detection_system.trails[pid])
                    for i in range(1, len(points)):
                        if points[i - 1] is None or points[i] is None:
                            continue
                        cv2.line(display_frame, points[i - 1], points[i], (0, 255, 255), 2)

            # FPS counter
            if detection_system.active_features[1]:
                fps_counter += 1
                if time.time() - fps_start >= 1:
                    detection_system.fps = fps_counter
                    fps_counter = 0
                    fps_start = time.time()

                cv2.putText(display_frame, f"FPS: {detection_system.fps}", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)

            # Счетчик людей
            if detection_system.active_features[3]:
                people_count = len(detection_system.detected_people)
                cv2.putText(display_frame, f"People: {people_count}", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 200, 0), 2)

                # История для графика
                detection_system.total_people_history.append(people_count)
                if len(detection_system.total_people_history) > 100:
                    detection_system.total_people_history.pop(0)

            # Статистика сессии
            session_time = int(time.time() - detection_system.session_start_time)
            cv2.putText(display_frame, f"Session: {session_time}s", (10, 95),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            cv2.putText(display_frame, f"Max: {detection_system.max_people}", (10, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

            # Камера
            camera_name = "Камера"
            for cam in detection_system.camera_options:
                if cam["id"] == detection_system.camera_source:
                    camera_name = cam["name"]
                    break

            cv2.putText(display_frame, f"Camera: {camera_name}", (10, 145),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

            # Сохранение кадра
            if detection_system.active_features[8] and current_boxes:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                filename = f"snapshots/detection_{timestamp}.jpg"
                os.makedirs("snapshots", exist_ok=True)
                cv2.imwrite(filename, display_frame)

                # Сохраняем в буфер для веб-интерфейса
                _, buffer = cv2.imencode('.jpg', display_frame)
                img_base64 = base64.b64encode(buffer).decode('utf-8')
                detection_system.snapshot_buffer.append({
                    'timestamp': datetime.now().strftime("%H:%M:%S"),
                    'image': img_base64,
                    'people': len(current_boxes)
                })
                if len(detection_system.snapshot_buffer) > 10:
                    detection_system.snapshot_buffer.pop(0)

            # Сохранение текущего кадра
            with detection_system.frame_lock:
                _, buffer = cv2.imencode('.jpg', display_frame)
                detection_system.current_frame = buffer.tobytes()

            frame_count += 1
            detection_system.total_detections = frame_count

        except Exception as e:
            logger.error(f"Ошибка в цикле детекции: {e}")
            failed_frames += 1
            time.sleep(0.1)
            continue

    # Очистка при остановке
    if detection_system.camera is not None:
        detection_system.camera.release()
    detection_system.camera = None
    logger.info("Детекция остановлена")


def generate_frames():
    """Генератор кадров для потоковой передачи"""
    while detection_system.is_running:
        if detection_system.current_frame:
            with detection_system.frame_lock:
                frame = detection_system.current_frame
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' +
                   frame + b'\r\n')
        time.sleep(0.03)  # ~30 FPS


# =======================
# FLASK ROUTES
# =======================

@app.route('/')
def index():
    """Главная страница"""
    # Получаем список доступных камер
    available_cameras = get_available_cameras()
    detection_system.camera_options[0]["name"] = "Встроенная камера Mac"
    return render_template('index.html',
                           camera_options=detection_system.camera_options,
                           available_cameras=available_cameras)


@app.route('/video_feed')
def video_feed():
    """Потоковое видео"""
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/start_detection', methods=['POST'])
def start_detection():
    """Запуск детекции"""
    if not detection_system.is_running:
        if initialize_camera():
            detection_system.is_running = True
            detection_system.detection_thread = threading.Thread(target=detection_loop)
            detection_system.detection_thread.daemon = True
            detection_system.detection_thread.start()
            return jsonify({'status': 'started', 'message': 'Детекция запущена'})
        else:
            return jsonify({'status': 'error', 'message': 'Не удалось инициализировать камеру'})
    return jsonify({'status': 'already_running', 'message': 'Детекция уже запущена'})


@app.route('/stop_detection', methods=['POST'])
def stop_detection():
    """Остановка детекции"""
    detection_system.is_running = False
    if detection_system.detection_thread:
        detection_system.detection_thread.join(timeout=2)
    if detection_system.camera:
        detection_system.camera.release()
    detection_system.camera = None
    return jsonify({'status': 'stopped', 'message': 'Детекция остановлена'})


@app.route('/toggle_feature', methods=['POST'])
def toggle_feature():
    """Включение/выключение функции"""
    data = request.json
    feature_id = data.get('feature_id')
    if feature_id in detection_system.active_features:
        detection_system.active_features[feature_id] = not detection_system.active_features[feature_id]
        return jsonify({
            'status': 'success',
            'feature_id': feature_id,
            'enabled': detection_system.active_features[feature_id]
        })
    return jsonify({'status': 'error', 'message': 'Неверный ID функции'})


@app.route('/get_status', methods=['GET'])
def get_status():
    """Получение текущего статуса системы"""
    status = {
        'is_running': detection_system.is_running,
        'fps': detection_system.fps,
        'people_count': len(detection_system.detected_people),
        'max_people': detection_system.max_people,
        'total_detections': detection_system.total_detections,
        'session_time': int(time.time() - detection_system.session_start_time),
        'active_features': detection_system.active_features,
        'feature_descriptions': detection_system.feature_descriptions,
        'snapshots': detection_system.snapshot_buffer[-5:] if detection_system.snapshot_buffer else [],
        'current_camera': detection_system.camera_source,
        'camera_options': detection_system.camera_options
    }
    return jsonify(status)


@app.route('/get_stats', methods=['GET'])
def get_stats():
    """Получение статистики для графиков"""
    stats = {
        'people_history': detection_system.total_people_history,
        'timestamps': list(range(len(detection_system.total_people_history)))
    }
    return jsonify(stats)


@app.route('/save_snapshot', methods=['POST'])
def save_snapshot():
    """Сохранение снимка"""
    if detection_system.current_frame:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"snapshots/snapshot_{timestamp}.jpg"
        os.makedirs("snapshots", exist_ok=True)

        # Сохранение файла
        with open(filename, 'wb') as f:
            f.write(detection_system.current_frame)

        # Добавление в буфер
        img_base64 = base64.b64encode(detection_system.current_frame).decode('utf-8')
        detection_system.snapshot_buffer.append({
            'timestamp': datetime.now().strftime("%H:%M:%S"),
            'image': img_base64,
            'people': len(detection_system.detected_people)
        })
        if len(detection_system.snapshot_buffer) > 10:
            detection_system.snapshot_buffer.pop(0)

        return jsonify({'status': 'success', 'filename': filename})
    return jsonify({'status': 'error', 'message': 'Нет доступных кадров'})


@app.route('/clear_snapshots', methods=['POST'])
def clear_snapshots():
    """Очистка буфера снимков"""
    detection_system.snapshot_buffer = []
    return jsonify({'status': 'success', 'message': 'Снимки очищены'})


@app.route('/change_camera', methods=['POST'])
def change_camera():
    """Смена камеры"""
    data = request.json
    camera_source = data.get('camera_source')

    # Преобразуем в нужный тип
    if camera_source == "iphone":
        camera_id = "iphone"
    elif camera_source.isdigit():
        camera_id = int(camera_source)
    else:
        camera_id = camera_source

    # Остановка текущей детекции
    was_running = detection_system.is_running
    if was_running:
        detection_system.is_running = False
        if detection_system.detection_thread:
            detection_system.detection_thread.join(timeout=2)

    # Смена камеры
    detection_system.camera_source = camera_id

    # Перезапуск если был запущен
    if was_running:
        detection_system.is_running = True
        detection_system.detection_thread = threading.Thread(target=detection_loop)
        detection_system.detection_thread.daemon = True
        detection_system.detection_thread.start()

    return jsonify({'status': 'success', 'camera_source': camera_id})


@app.route('/get_available_cameras', methods=['GET'])
def get_available_cameras_route():
    """Получение списка доступных камер"""
    available_cameras = get_available_cameras()
    return jsonify({'cameras': available_cameras})


@app.route('/reset_stats', methods=['POST'])
def reset_stats():
    """Сброс статистики"""
    detection_system.max_people = 0
    detection_system.total_people_history = []
    detection_system.session_start_time = time.time()
    detection_system.total_detections = 0
    detection_system.detected_people = {}
    detection_system.person_id = 0
    detection_system.trails = {}
    detection_system.prev_boxes = {}
    return jsonify({'status': 'success', 'message': 'Статистика сброшена'})


@app.route('/update_iphone_settings', methods=['POST'])
def update_iphone_settings():
    """Обновление настроек iPhone"""
    data = request.json
    ip = data.get('ip', '192.168.1.100')
    port = data.get('port', 8080)

    detection_system.iphone_ip = ip
    detection_system.iphone_port = port

    return jsonify({
        'status': 'success',
        'message': f'Настройки iPhone обновлены: {ip}:{port}'
    })


@app.route('/health', methods=['GET'])
def health():
    """Проверка работоспособности"""
    return jsonify({
        'status': 'ok',
        'model_loaded': detection_system.net is not None,
        'is_running': detection_system.is_running,
        'timestamp': datetime.now().isoformat()
    })


# ==========================================
# НИКС ENDPOINTS - Тепловая карта и прогноз
# ==========================================

@app.route('/get_heatmap', methods=['GET'])
def get_heatmap():
    """Получить текущую тепловую карту"""
    if not detection_system.heatmap_generator:
        return jsonify({'status': 'error', 'message': 'Тепловая карта не инициализирована'})
    
    try:
        # Получить зоны
        zones = detection_system.heatmap_generator.get_zone_heatmap()
        congestion = detection_system.heatmap_generator.get_congestion_level()
        hotspots = detection_system.heatmap_generator.get_hotspots(threshold_percentile=75)
        
        return jsonify({
            'status': 'success',
            'zones': zones,
            'congestion_level': float(congestion),
            'hotspots': [
                {'x': int(x), 'y': int(y), 'intensity': float(intensity)}
                for x, y, intensity in hotspots[:10]
            ],
            'total_people': len(detection_system.detected_people)
        })
    except Exception as e:
        logger.error(f"Ошибка при получении тепловой карты: {e}")
        return jsonify({'status': 'error', 'message': str(e)})


@app.route('/get_heatmap_image', methods=['GET'])
def get_heatmap_image():
    """Получить изображение тепловой карты с затемненной камерой"""
    if not detection_system.heatmap_generator:
        return jsonify({'status': 'error', 'message': 'Тепловая карта недоступна'})
    
    try:
        # Получить размеры из генератора тепловой карты
        frame_height = detection_system.heatmap_generator.frame_height
        frame_width = detection_system.heatmap_generator.frame_width
        
        # Создать затемненный кадр (как фоновый слой для тепловой карты)
        # Это будет почти черный кадр с еле видимой текстурой
        if detection_system.current_frame:
            try:
                nparr = np.frombuffer(detection_system.current_frame, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if frame is not None and frame.shape[:2] == (frame_height, frame_width):
                    # Затемнить кадр до 5% яркости (еле видимый фон)
                    frame = (frame * 0.05).astype(np.uint8)
                else:
                    # Создать темный кадр если декодирование не работает
                    frame = np.zeros((frame_height, frame_width, 3), dtype=np.uint8)
            except:
                frame = np.zeros((frame_height, frame_width, 3), dtype=np.uint8)
        else:
            frame = np.zeros((frame_height, frame_width, 3), dtype=np.uint8)
        
        # Наложить тепловую карту на затемненный кадр
        heatmap_color = detection_system.heatmap_generator.get_heatmap_image()
        
        # Убедиться что размеры совпадают
        if heatmap_color.shape[:2] != frame.shape[:2]:
            heatmap_color = cv2.resize(heatmap_color, (frame_width, frame_height), interpolation=cv2.INTER_LINEAR)
        
        # Смешать кадр и тепловую карту: 80% тепловая карта, 20% темный кадр
        heatmap_frame = cv2.addWeighted(frame, 0.2, heatmap_color, 0.8, 0)
        
        # Нарисовать сетку зон (3x3)
        h, w = heatmap_frame.shape[:2]
        h_third = h // 3
        w_third = w // 3
        
        color_grid = (100, 100, 100)
        thickness_grid = 1
        
        # Вертикальные линии сетки
        cv2.line(heatmap_frame, (w_third, 0), (w_third, h), color_grid, thickness_grid)
        cv2.line(heatmap_frame, (2 * w_third, 0), (2 * w_third, h), color_grid, thickness_grid)
        
        # Горизонтальные линии сетки
        cv2.line(heatmap_frame, (0, h_third), (w, h_third), color_grid, thickness_grid)
        cv2.line(heatmap_frame, (0, 2 * h_third), (w, 2 * h_third), color_grid, thickness_grid)
        
        # Кодировать в base64
        _, buffer = cv2.imencode('.jpg', heatmap_frame)
        heatmap_base64 = base64.b64encode(buffer).decode('utf-8')
        
        return jsonify({
            'status': 'success',
            'image': heatmap_base64
        })
    except Exception as e:
        logger.error(f"Ошибка при создании изображения тепловой карты: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'status': 'error', 'message': str(e)})


@app.route('/get_risk_zones', methods=['GET'])
def get_risk_zones():
    """Получить рисковые зоны"""
    if not detection_system.heatmap_generator or not detection_system.risk_zone_detector:
        return jsonify({'status': 'error', 'message': 'Детектор рисковых зон не инициализирован'})
    
    try:
        risk_zones = detection_system.risk_zone_detector.detect_risk_zones(
            detection_system.heatmap_generator
        )
        trend = detection_system.risk_zone_detector.get_trend()
        
        return jsonify({
            'status': 'success',
            'risk_zones': risk_zones,
            'trend': trend,
            'alerts': len([z for z in risk_zones if z['status'] in ['HIGH', 'CRITICAL']])
        })
    except Exception as e:
        logger.error(f"Ошибка при получении рисковых зон: {e}")
        return jsonify({'status': 'error', 'message': str(e)})


@app.route('/predict_load', methods=['GET'])
def predict_load():
    """Получить прогноз загруженности на 10, 30 и 60 минут"""
    if not detection_system.load_predictor:
        return jsonify({'status': 'error', 'message': 'Предиктор не инициализирован'})
    
    try:
        forecast_minutes = [10, 30, 60]
        forecast = detection_system.load_predictor.predict(forecast_minutes)
        stats = detection_system.load_predictor.get_statistics()
        
        # Получить рекомендации
        current_people = len(detection_system.detected_people)
        current_congestion = 0
        if detection_system.heatmap_generator:
            current_congestion = detection_system.heatmap_generator.get_congestion_level()
        
        recommendations = RecommendationEngine.get_recommendations(
            forecast, current_people, current_congestion
        )
        
        return jsonify({
            'status': 'success',
            'forecast': forecast,
            'statistics': stats,
            'recommendations': recommendations,
            'current_people': current_people,
            'current_congestion': current_congestion
        })
    except Exception as e:
        logger.error(f"Ошибка при прогнозировании: {e}")
        return jsonify({'status': 'error', 'message': str(e)})


@app.route('/get_hourly_forecast', methods=['GET'])
def get_hourly_forecast():
    """Получить почасовой прогноз на основе исторических данных"""
    if not detection_system.load_predictor:
        return jsonify({'status': 'error', 'message': 'Предиктор не инициализирован'})
    
    try:
        now = datetime.now()
        start_hour = now.hour
        end_hour = (start_hour + 8) % 24  # Прогноз на 8 часов вперед
        
        if end_hour < start_hour:
            # Переход через полночь
            predictions = detection_system.load_predictor.predict_time_range(start_hour, 23)
            predictions.update(detection_system.load_predictor.predict_time_range(0, end_hour))
        else:
            predictions = detection_system.load_predictor.predict_time_range(start_hour, end_hour)
        
        return jsonify({
            'status': 'success',
            'hourly_forecast': predictions
        })
    except Exception as e:
        logger.error(f"Ошибка при получении почасового прогноза: {e}")
        return jsonify({'status': 'error', 'message': str(e)})


@app.route('/niks_status', methods=['GET'])
def niks_status():
    """Получить полный статус системы НИКС"""
    try:
        status = {
            'system_running': detection_system.is_running,
            'heatmap_enabled': detection_system.enable_heatmap,
            'prediction_enabled': detection_system.enable_prediction,
            'risk_detection_enabled': detection_system.enable_risk_detection,
            'current_people': len(detection_system.detected_people),
            'components': {
                'heatmap': detection_system.heatmap_generator is not None,
                'predictor': detection_system.load_predictor is not None,
                'risk_detector': detection_system.risk_zone_detector is not None
            }
        }
        
        if detection_system.heatmap_generator:
            status['heatmap_data'] = {
                'congestion': detection_system.heatmap_generator.get_congestion_level(),
                'zones': detection_system.heatmap_generator.get_zone_heatmap()
            }
        
        return jsonify(status)
    except Exception as e:
        logger.error(f"Ошибка при получении статуса НИКС: {e}")
        return jsonify({'status': 'error', 'message': str(e)})


@app.route('/toggle_niks_component', methods=['POST'])
def toggle_niks_component():
    """Включить/выключить компонент НИКС"""
    data = request.json
    component = data.get('component')
    
    try:
        if component == 'heatmap':
            detection_system.enable_heatmap = not detection_system.enable_heatmap
        elif component == 'prediction':
            detection_system.enable_prediction = not detection_system.enable_prediction
        elif component == 'risk_detection':
            detection_system.enable_risk_detection = not detection_system.enable_risk_detection
        else:
            return jsonify({'status': 'error', 'message': 'Неизвестный компонент'})
        
        return jsonify({
            'status': 'success',
            'component': component,
            'enabled': getattr(detection_system, f'enable_{component}')
        })
    except Exception as e:
        logger.error(f"Ошибка при переключении компонента: {e}")
        return jsonify({'status': 'error', 'message': str(e)})


@app.route('/get_movement_vectors', methods=['GET'])
def get_movement_vectors():
    """Получить векторы движения людей"""
    if not detection_system.heatmap_generator:
        return jsonify({'status': 'error', 'message': 'Тепловая карта не инициализирована'})
    
    try:
        movements = detection_system.heatmap_generator.get_movement_vectors()
        
        # Преобразовать для JSON
        movements_data = {}
        for person_id, movement in movements.items():
            movements_data[str(person_id)] = {
                'start': [int(movement['start'][0]), int(movement['start'][1])],
                'end': [int(movement['end'][0]), int(movement['end'][1])],
                'velocity': [float(movement['velocity'][0]), float(movement['velocity'][1])],
                'speed': float(movement['speed'])
            }
        
        return jsonify({
            'status': 'success',
            'movements': movements_data
        })
    except Exception as e:
        logger.error(f"Ошибка при получении векторов движения: {e}")
        return jsonify({'status': 'error', 'message': str(e)})


@app.route('/get_performance_metrics', methods=['GET'])
def get_performance_metrics():
    """Получить метрики производительности"""
    try:
        stats = detection_system.load_predictor.get_statistics()
        
        metrics = {
            'current_occupancy': len(detection_system.detected_people),
            'statistics': stats,
            'fps': detection_system.fps,
            'session_duration': int(time.time() - detection_system.session_start_time)
        }
        
        if detection_system.heatmap_generator:
            metrics['congestion'] = detection_system.heatmap_generator.get_congestion_level()
            metrics['hotspots_count'] = len(detection_system.heatmap_generator.get_hotspots())
        
        return jsonify({
            'status': 'success',
            'metrics': metrics
        })
    except Exception as e:
        logger.error(f"Ошибка при получении метрик: {e}")
        return jsonify({'status': 'error', 'message': str(e)})


if __name__ == '__main__':
    # Создание необходимых директорий
    os.makedirs("snapshots", exist_ok=True)

    # Запуск Flask приложения
    print("=" * 60)
    print("НИКС - Система мониторинга загруженности помещений")
    print("=" * 60)
    print("Доступные URL:")
    print(f"  - Основной интерфейс: http://localhost:5000")
    print(f"  - Статус системы: http://localhost:5000/health")
    print(f"  - Тепловая карта: http://localhost:5000/get_heatmap")
    print(f"  - Прогноз: http://localhost:5000/predict_load")
    print(f"  - Рисковые зоны: http://localhost:5000/get_risk_zones")
    print(f"  - Для iPhone: http://localhost:5000 (если в одной сети)")
    print("=" * 60)

    app.run(host='0.0.0.0', port=5000, debug=True, threaded=True, use_reloader=False)