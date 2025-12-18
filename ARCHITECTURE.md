# 📁 НИКС - Структура проекта

## Полная организация файлов

```
/Users/l1tv1n/PycharmProjects/test/
│
├── 🐍 Python приложение
│   ├── app.py                    # Основное Flask приложение + API endpoints
│   ├── heatmap.py                # Модуль тепловой карты и анализа зон
│   ├── predictor.py              # Модуль прогнозирования загруженности
│   ├── people_counter.py         # Утилиты для детекции (базовое ядро)
│   └── examples.py               # Примеры использования API
│
├── 🌐 Web интерфейс
│   ├── templates/
│   │   └── index.html            # Главная HTML страница с JS логикой
│   └── static/                   # Статические файлы (CSS, JS, изображения)
│
├── 🤖 Модели ML
│   └── models/
│       ├── MobileNetSSD_deploy.caffemodel          # Основная модель (25+ MB)
│       ├── MobileNetSSD_deploy.prototxt            # Конфигурация модели
│       └── MobileNetSSD_deploy.prototxt.txt        # Резервная копия
│
├── 📦 Фото/Видео
│   ├── snapshots/                # Сохраненные снимки
│   ├── recordings/               # Видеозаписи (если включено)
│   └── logs/                     # Логи системы
│
├── 📋 Конфигурация и документация
│   ├── requirements.txt           # Зависимости Python
│   ├── config.json                # Конфигурация НИКС
│   ├── README.md                  # Полная документация
│   ├── QUICKSTART.md              # Быстрый старт (5 минут)
│   └── ARCHITECTURE.md            # Этот файл - структура проекта
│
└── re.txt                         # Файл с какими-то данными (опционально)
```

## 🏗️ Архитектура компонентов

### 1️⃣ Backend (Python + Flask)

```
┌─────────────────────────────────────────────────────┐
│                   app.py                            │
│            (Flask веб-приложение)                   │
├─────────────────────────────────────────────────────┤
│                                                     │
│  DetectionSystem (главный класс)                    │
│  ├── Управление камерой (Mac, iPhone, USB)          │
│  ├── Детекция людей (MobileNetSSD)                  │
│  ├── Интеграция с НИКС компонентами                 │
│  └── WebSocket и REST API                          │
│                                                     │
│  Компоненты НИКС:                                   │
│  ├── heatmap_generator (HeatmapGenerator)           │
│  ├── load_predictor (LoadPredictor)                 │
│  ├── risk_zone_detector (RiskZoneDetector)          │
│  └── heatmap_ui (InteractiveHeatmapUI)              │
│                                                     │
└─────────────────────────────────────────────────────┘
```

### 2️⃣ Frontend (HTML + JavaScript)

```
┌─────────────────────────────────────────────────────┐
│              index.html                             │
│         (Web-интерфейс + JavaScript)                │
├─────────────────────────────────────────────────────┤
│                                                     │
│  Левая часть:                                       │
│  ├── Видеопоток с камеры                            │
│  ├── Управление камерой                             │
│  ├── Кнопки запуска/остановки                       │
│  └── График количества людей                        │
│                                                     │
│  Правая часть:                                      │
│  ├── Статистика в реальном времени                  │
│  ├── Функции системы (включение/выключение)         │
│  ├── Последние снимки                               │
│  └── Информация о системе                           │
│                                                     │
│  НИКС секции (внизу):                               │
│  ├── Интерактивная тепловая карта                   │
│  ├── Распределение по зонам (3×3)                   │
│  ├── Прогноз загруженности                          │
│  ├── Рекомендации                                   │
│  └── Рисковые зоны                                  │
│                                                     │
└─────────────────────────────────────────────────────┘
```

## 📡 API Структура

### REST Endpoints

```
http://localhost:5000/

Видео и управление:
├── GET  /video_feed              → Потоковое видео
├── POST /start_detection         → Запуск
├── POST /stop_detection          → Остановка
├── POST /change_camera           → Смена камеры
└── POST /update_iphone_settings  → Настройки iPhone

Статистика:
├── GET  /get_status              → Общий статус
├── GET  /get_stats               → История данных
├── GET  /get_available_cameras   → Доступные камеры
├── GET  /health                  → Проверка работы
└── GET  /niks_status             → Статус компонентов

НИКС - Тепловая карта:
├── GET  /get_heatmap             → Данные зон (JSON)
├── GET  /get_heatmap_image       → Изображение (base64)
└── GET  /get_hotspots            → Горячие точки

НИКС - Прогнозирование:
├── GET  /predict_load            → Прогноз (10/30/60 мин)
├── GET  /get_hourly_forecast     → Почасовой прогноз
└── GET  /get_performance_metrics → Метрики

НИКС - Рисковые зоны:
├── GET  /get_risk_zones          → Обнаруженные риски
├── GET  /get_movement_vectors    → Векторы движения
└── POST /toggle_niks_component   → Включить/выключить

Управление снимками:
├── POST /save_snapshot           → Сохранить кадр
├── POST /clear_snapshots         → Очистить снимки
└── POST /reset_stats             → Сбросить статистику
```

## 🔄 Data Flow (Поток данных)

```
Camera Input
    ↓
[app.py] detection_loop()
    ↓
OpenCV + MobileNetSSD (детекция)
    ↓
├─→ [heatmap.py] HeatmapGenerator
│   ├─→ Обновление сетки
│   ├─→ Анализ зон
│   ├─→ Горячие точки
│   └─→ Визуализация
│
├─→ [predictor.py] LoadPredictor
│   ├─→ История измерений
│   ├─→ Линейная регрессия
│   ├─→ Прогноз (10/30/60 мин)
│   └─→ Рекомендации
│
└─→ [heatmap.py] RiskZoneDetector
    ├─→ Анализ горячих точек
    ├─→ Определение уровня риска
    └─→ Тренд загруженности

    ↓
[app.py] API Endpoints
    ↓
JSON Response
    ↓
[index.html] JavaScript handlers
    ↓
Web Browser Display (в реальном времени)
```

## 🔧 Основные классы и их ответственность

### app.py

```python
class DetectionSystem:
    """Главный класс, управляет всеми компонентами"""
    - camera              # Захват видео
    - net                 # Нейросеть MobileNetSSD
    - detected_people     # Отслеживаемые люди
    - heatmap_generator   # Компонент тепловой карты
    - load_predictor      # Компонент прогнозирования
    - risk_zone_detector  # Детектор рисковых зон
```

### heatmap.py

```python
class HeatmapGenerator:
    """Генерирует и управляет тепловой картой"""
    - heatmap             # Аккумулятор интенсивности
    - zones               # Данные по 9 зонам
    - hotspots            # Горячие точки

class RiskZoneDetector:
    """Обнаруживает опасные зоны"""
    - detect_risk_zones() # Анализирует риски
    - get_trend()         # Определяет тренд

class InteractiveHeatmapUI:
    """UI компонент тепловой карты"""
    - draw_zones()        # Рисует зоны
    - draw_vectors()      # Рисует движение
```

### predictor.py

```python
class LoadPredictor:
    """Прогнозирует загруженность"""
    - predict()           # Прогноз на периоды
    - get_statistics()    # Статистика
    - hourly_stats        # История по часам

class SeasonalPredictor:
    """Сезонная прогнозирование"""
    - predict_based_on_patterns()

class RecommendationEngine:
    """Генерирует рекомендации"""
    - get_recommendations()
```

## 🌐 HTTP Request/Response примеры

### Пример 1: Получить тепловую карту

**Request:**
```
GET /get_heatmap HTTP/1.1
Host: localhost:5000
```

**Response:**
```json
{
  "status": "success",
  "zones": {
    "top_left": 5.2,
    "top_center": 12.4,
    "middle_center": 18.7,
    ...
  },
  "congestion_level": 0.65,
  "hotspots": [
    {"x": 320, "y": 240, "intensity": 15.3},
    ...
  ],
  "total_people": 3
}
```

### Пример 2: Получить прогноз

**Request:**
```
GET /predict_load HTTP/1.1
Host: localhost:5000
```

**Response:**
```json
{
  "status": "success",
  "forecast": {
    "forecasts": {
      "10": {
        "people_count": 4,
        "current_count": 3,
        "change": 1,
        "confidence": 0.85,
        "trend": "INCREASING"
      },
      "30": {...},
      "60": {...}
    }
  },
  "recommendations": {
    "alerts": [...],
    "for_visitors": ["Сейчас хороший момент..."],
    "for_management": [...]
  }
}
```

## 📊 Конфигурационные параметры

### config.json

```json
{
  "detection": {
    "confidence_threshold": 0.45,  # Минимальная уверенность
    "min_detection_area": 1000     # Минимальный размер
  },
  "heatmap": {
    "grid_size": 32,               # Размер ячейки
    "decay_factor": 0.95           # Затухание старых данных
  },
  "prediction": {
    "history_size": 3600,          # История в секундах
    "forecast_periods": [10, 30, 60]
  }
}
```

## 🔌 Интеграция с внешними системами

### Через REST API

```python
import requests

# Получить данные
response = requests.get('http://localhost:5000/get_heatmap')
data = response.json()
congestion = data['congestion_level']
```

### Через WebSocket (будущее)

```javascript
const ws = new WebSocket('ws://localhost:5000/realtime');
ws.onmessage = (event) => {
    const data = JSON.parse(event.data);
    console.log('Congestion:', data.congestion);
};
```

## 🎯 Расширение функциональности

### Добавить новую функцию в `features`:

1. Отредактируйте `app.py`:
```python
self.active_features[16] = True  # Новая функция

self.feature_descriptions[16] = "Моя новая функция"
```

2. Добавьте логику в `detection_loop()`

3. Обновите UI в `index.html`

### Добавить новый API endpoint:

```python
@app.route('/my_endpoint', methods=['GET'])
def my_endpoint():
    data = {...}
    return jsonify(data)
```

## 📈 Production Deployment

### Docker контейнеризация

```dockerfile
FROM python:3.10
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt
CMD ["python", "app.py"]
```

### Запуск с Gunicorn

```bash
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

## 🔐 Безопасность

- Все данные обезличены (нет распознавания лиц)
- Нет прямого доступа к личной информации
- CORS настроен для безопасности
- Логирование всех действий

## 📝 Логирование

Логи в:
- Console (stdout)
- Файл `logs/niks.log` (если настроено)

Уровни:
- DEBUG - Подробная информация
- INFO - Основные события
- WARNING - Предупреждения
- ERROR - Ошибки

## 🚀 Производительность

### Оптимизация

- OpenCV использует GPU когда возможно
- Многопоточность для независимой работы компонентов
- Кэширование результатов
- Эффективное использование памяти

### Мониторинг

Доступны метрики:
- FPS (кадров в секунду)
- CPU usage
- Memory usage
- Accuracy

## 📚 Библиотеки и зависимости

```
Flask 2.3          - Web framework
OpenCV 4.8         - Computer Vision
NumPy 1.24         - Numerical computations
Werkzeug 2.3       - WSGI utility
```

---

**НИКС** - Делаем пространства безопаснее и комфортнее! 🎯
