# 🎉 НИКС - Полное руководство по внедрению

## 📋 Содержание

1. [Что было реализовано](#-что-было-реализовано)
2. [Структура файлов](#-структура-файлов)
3. [Установка](#-установка)
4. [Запуск](#-запуск)
5. [Использование](#-использование)
6. [API Документация](#-api-документация)
7. [Примеры](#-примеры)
8. [Решение проблем](#-решение-проблем)

---

## ✨ Что было реализовано

### Основные компоненты

#### 1. **Система детекции людей** ✅
- Использует нейросеть MobileNet SSD
- Детекция людей в реальном времени с вероятностью
- Отслеживание уникальных людей (трекирование)
- Поддержка встроенной MacBook камеры, USB-камер и iPhone по Wi-Fi

#### 2. **Интерактивная тепловая карта** ✅ 
- `heatmap.py` - полный модуль тепловой карты
- Визуализация плотности скопления людей
- Анализ 9 зон помещения (сетка 3×3)
- Определение горячих точек (top spots)
- Вычисление уровня загруженности (0-100%)
- Анализ векторов движения

#### 3. **Прогнозирование загруженности** ✅
- `predictor.py` - модуль с 3 классами прогнозирования
- **LoadPredictor**: Линейная регрессия для краткосрочных прогнозов
  - Прогнозы на 10, 30 и 60 минут
  - Анализ трендов (Растет/Снижается/Стабильно)
  - Почасовые прогнозы на основе истории
  - Вычисление уверенности (R²)
- **SeasonalPredictor**: Анализ сезонности по дням недели
- **RecommendationEngine**: Генерация рекомендаций

#### 4. **Обнаружение рисковых зон** ✅
- Определение областей критической перегрузки
- 4 уровня риска: LOW, MEDIUM, HIGH, CRITICAL
- Анализ динамики загруженности
- Автоматическое оповещение

#### 5. **Web-интерфейс** ✅
- Минималистичный дизайн вдохновленный Apple
- Видеопоток в реальном времени
- 15 функций детекции (включение/выключение)
- Интерактивная тепловая карта
- Рекомендации в реальном времени
- Адаптивный дизайн для мобильных

#### 6. **REST API** ✅
- 23 endpoints для полного управления
- JSON responses для всех операций
- Поддержка CORS

---

## 📁 Структура файлов

```
/Users/l1tv1n/PycharmProjects/test/

# Основные модули Python
├── app.py                    (739 строк, Flask + API + управление)
├── heatmap.py                (450+ строк, Тепловая карта + анализ зон)
├── predictor.py              (350+ строк, Прогнозирование + рекомендации)
├── people_counter.py         (198 строк, Базовое ядро детекции)
├── examples.py               (550+ строк, Примеры использования API)

# Web интерфейс
├── templates/
│   └── index.html            (1464 строк, Весь UI + JavaScript)
└── static/                   (Папка для статических файлов)

# Модели
└── models/
    ├── MobileNetSSD_deploy.caffemodel
    ├── MobileNetSSD_deploy.prototxt
    └── MobileNetSSD_deploy.prototxt.txt

# Данные
├── snapshots/                (Сохраненные снимки)
├── recordings/               (Видеозаписи)
├── logs/                     (Логи системы)

# Конфигурация
├── requirements.txt          (Зависимости Python)
├── config.json               (Полная конфигурация системы)

# Документация
├── README.md                 (Полная документация - 400+ строк)
├── QUICKSTART.md             (Быстрый старт - 350+ строк)
├── ARCHITECTURE.md           (Архитектура - 400+ строк)
└── re.txt                    (Дополнительные данные)
```

---

## 🚀 Установка

### Требования
- Python 3.8+
- pip (package manager)
- 4 GB RAM минимум
- webcam или IP камера

### Шаг 1: Установка зависимостей

```bash
cd /Users/l1tv1n/PycharmProjects/test
pip install -r requirements.txt
```

Зависимости:
- Flask 2.3.2
- opencv-python 4.8.0.74
- numpy 1.24.3
- Werkzeug 2.3.6
- Jinja2 3.1.2

### Шаг 2: Проверка моделей

Убедитесь, что в `models/` есть:
```
✓ MobileNetSSD_deploy.caffemodel (26 MB)
✓ MobileNetSSD_deploy.prototxt
```

Если отсутствуют, загрузите с GitHub:
https://github.com/chuanqi305/MobileNet-SSD

---

## ▶️ Запуск

### Основной запуск

```bash
python app.py
```

Вы увидите:
```
============================================================
НИКС - Система мониторинга загруженности помещений
============================================================
Доступные URL:
  - Основной интерфейс: http://localhost:5000
  - Статус системы: http://localhost:5000/health
  - Тепловая карта: http://localhost:5000/get_heatmap
  - Прогноз: http://localhost:5000/predict_load
  - Рисковые зоны: http://localhost:5000/get_risk_zones
============================================================
```

### Запуск примеров

```bash
python examples.py
```

Интерактивное меню с примерами использования API.

---

## 🎮 Использование

### Веб-интерфейс

1. Откройте `http://localhost:5000` в браузере
2. Нажмите "Запуск детекции"
3. Система начнет анализировать видеопоток
4. Видите зеленые боксы вокруг людей

### API

Все endpoints возвращают JSON:

```bash
# Получить статус
curl http://localhost:5000/health

# Получить тепловую карту
curl http://localhost:5000/get_heatmap

# Получить прогноз
curl http://localhost:5000/predict_load
```

### Python Script

```python
import requests

# Запустить детекцию
requests.post('http://localhost:5000/start_detection')

# Получить текущее количество людей
response = requests.get('http://localhost:5000/get_status')
people = response.json()['people_count']
print(f"People: {people}")

# Получить прогноз
response = requests.get('http://localhost:5000/predict_load')
forecast = response.json()['forecast']['forecasts']['30']
print(f"30-minute forecast: {forecast['people_count']} people")
```

---

## 📊 API Документация

### Статус и управление

| Endpoint | Метод | Описание |
|----------|-------|---------|
| `/health` | GET | Проверка работы системы |
| `/get_status` | GET | Получить текущий статус |
| `/start_detection` | POST | Запустить детекцию |
| `/stop_detection` | POST | Остановить детекцию |
| `/change_camera` | POST | Смена камеры |

### НИКС - Тепловая карта

| Endpoint | Метод | Описание |
|----------|-------|---------|
| `/get_heatmap` | GET | Данные тепловой карты (JSON) |
| `/get_heatmap_image` | GET | Изображение тепловой карты (base64) |
| `/get_zone_heatmap` | GET | Данные по 9 зонам |

### НИКС - Прогнозирование

| Endpoint | Метод | Описание |
|----------|-------|---------|
| `/predict_load` | GET | Прогноз на 10, 30, 60 мин |
| `/get_hourly_forecast` | GET | Почасовой прогноз |
| `/get_performance_metrics` | GET | Метрики производительности |

### НИКС - Риски и движение

| Endpoint | Метод | Описание |
|----------|-------|---------|
| `/get_risk_zones` | GET | Обнаруженные рисковые зоны |
| `/get_movement_vectors` | GET | Векторы движения людей |
| `/niks_status` | GET | Статус всех компонентов |

### Управление данными

| Endpoint | Метод | Описание |
|----------|-------|---------|
| `/save_snapshot` | POST | Сохранить снимок |
| `/clear_snapshots` | POST | Очистить буфер снимков |
| `/reset_stats` | POST | Сбросить статистику |

---

## 📖 Примеры

### Пример 1: Мониторинг загруженности

```python
import requests
import time

while True:
    resp = requests.get('http://localhost:5000/get_heatmap')
    data = resp.json()
    
    congestion = data['congestion_level'] * 100
    people = data['total_people']
    
    print(f"People: {people:3d} | Congestion: {congestion:5.1f}%")
    
    if congestion > 80:
        print("⚠️  WARNING: Area is overcrowded!")
    
    time.sleep(5)
```

### Пример 2: Прогнозирование нагрузки

```python
import requests

resp = requests.get('http://localhost:5000/predict_load')
data = resp.json()

forecasts = data['forecast']['forecasts']

for period, forecast in forecasts.items():
    print(f"{period} min: {forecast['people_count']} people (trend: {forecast['trend']})")
```

### Пример 3: Обнаружение рисковых зон

```python
import requests

resp = requests.get('http://localhost:5000/get_risk_zones')
data = resp.json()

if data['risk_zones']:
    print(f"Found {len(data['risk_zones'])} risk zones:")
    for zone in data['risk_zones']:
        print(f"  - {zone['status']}: {zone['congestion_level']*100:.0f}%")
else:
    print("✓ No risk zones detected")
```

### Пример 4: Интеграция с внешней системой

```python
import requests
import json

def send_alert_if_overcrowded(threshold=0.9):
    """Отправить алерт если помещение переполнено"""
    resp = requests.get('http://localhost:5000/get_heatmap')
    congestion = resp.json()['congestion_level']
    
    if congestion > threshold:
        # Отправить email, SMS, webhook и т.д.
        alert_data = {
            'level': 'CRITICAL',
            'congestion': congestion,
            'timestamp': datetime.now().isoformat()
        }
        # requests.post('https://your-service.com/alert', json=alert_data)
        print(f"🚨 ALERT SENT: Congestion at {congestion*100:.0f}%")

# Проверка каждые 10 секунд
while True:
    send_alert_if_overcrowded()
    time.sleep(10)
```

---

## 🐛 Решение проблем

### Проблема: Модель не загружается

**Решение:**
```bash
# Проверьте наличие файлов
ls -lh models/

# Должны быть:
# - MobileNetSSD_deploy.caffemodel (~26 MB)
# - MobileNetSSD_deploy.prototxt
```

### Проблема: Камера не работает

**Решение:**
```bash
# Mac: Дайте разрешение
System Preferences → Security & Privacy → Camera

# Затем перезагрузите приложение
python app.py
```

### Проблема: Port 5000 already in use

**Решение:**
```bash
# Найти процесс
lsof -i :5000

# Убить процесс
kill -9 <PID>

# Или запустить на другом порту
# Отредактируйте app.py, последняя строка:
app.run(host='0.0.0.0', port=5001)  # Измените port
```

### Проблема: Низкая производительность

**Решение:**
1. Отключите неиспользуемые функции в UI
2. Закройте другие приложения
3. Уменьшите разрешение камеры (в app.py)

---

## 📈 Метрики и мониторинг

### Основные метрики

| Метрика | Описание | Диапазон |
|---------|---------|----------|
| FPS | Кадры в секунду | 0-60 |
| People Count | Количество людей | 0+ |
| Congestion | Уровень загруженности | 0-1 |
| Confidence | Уверенность прогноза | 0-1 |
| Trend | Тренд изменения | ↑/→/↓ |

### Получить метрики

```python
import requests

resp = requests.get('http://localhost:5000/get_performance_metrics')
metrics = resp.json()['metrics']

print(f"FPS: {metrics['fps']}")
print(f"Current: {metrics['current_occupancy']} people")
print(f"Average: {metrics['statistics']['average_people']} people")
print(f"Max: {metrics['statistics']['max_people']} people")
```

---

## 🔧 Конфигурация

### config.json

Основные настройки:

```json
{
  "detection": {
    "confidence_threshold": 0.45,      # Порог уверенности
    "min_detection_area": 1000         # Минимальный размер
  },
  "heatmap": {
    "grid_size": 32,                   # Размер ячейки
    "decay_factor": 0.95               # Затухание
  },
  "web_interface": {
    "port": 5000                       # Порт Flask
  }
}
```

---

## 🌟 Особенности реализации

### 1. Эффективность памяти
- Используются deque с maxlen для ограничения памяти
- Автоматическое удаление старых данных

### 2. Многопоточность
- Основной цикл детекции в отдельном потоке
- Не блокирует веб-сервер

### 3. Обезличивание
- ✅ Нет распознавания лиц
- ✅ Нет личных данных
- ✅ Только статистика по людям

### 4. Real-time обновления
- WebSocket потенциал
- Текущее: HTTP polling
- Оптимальное для браузера

---

## 📱 Интеграция iPhone

### Способ 1: IP Webcam Pro

1. **На iPhone**: Установите IP Webcam Pro из App Store
2. **Запустите приложение** и запомните IP адрес
3. **На компьютере**: Введите IP в НИКС
4. **Выберите iPhone** в меню камер

### Способ 2: Camo (для Mac)

1. Установите Camo на Mac и iPhone
2. Подключите iPhone через USB
3. Автоматическое обнаружение в НИКС

---

## 🎯 Примеры использования

### В торговом центре
```
- Мониторинг загруженности в реальном времени
- Прогноз для управления потоками
- Рекомендации посетителям
- Оповещение при перегруженности
```

### В аэропорту
```
- Распределение по терминалам
- Контроль контрольно-пропускных пунктов
- Информирование пассажиров
- Анализ пиковых часов
```

### На массовом мероприятии
```
- Безопасность: контроль плотности
- Эвакуация: рекомендуемые пути
- Комфорт: направление потоков
- Аналитика: статистика по зонам
```

---

## ✅ Чек-лист развертывания

- [ ] Python 3.8+ установлен
- [ ] Зависимости установлены (`pip install -r requirements.txt`)
- [ ] Модели в папке `models/`
- [ ] Flask приложение запущено (`python app.py`)
- [ ] Веб-интерфейс доступен (`http://localhost:5000`)
- [ ] Камера подключена и работает
- [ ] Детекция запущена
- [ ] Тепловая карта отображается
- [ ] Прогноз генерируется
- [ ] API endpoints работают

---

## 🚀 Следующие шаги

1. **Расширение**: Добавьте собственные функции
2. **Интеграция**: Подключите к вашим системам
3. **Масштабирование**: Развернуть на облаке
4. **Мобильное приложение**: Создайте iOS/Android приложение
5. **ML**: Тренируйте собственные модели

---

## 📞 Поддержка

### Ошибки и проблемы

1. Проверьте логи в консоли
2. Посмотрите QUICKSTART.md
3. Прочитайте ARCHITECTURE.md
4. Используйте examples.py

### Документация

- `README.md` - Полная информация
- `QUICKSTART.md` - Быстрый старт
- `ARCHITECTURE.md` - Архитектура
- `examples.py` - Примеры кода

---

## 📄 Лицензия

НИКС - Система мониторинга загруженности помещений
© 2024 - Все права защищены

---

**НИКС** - Делаем пространства безопаснее и комфортнее! 🎯

```
   ___   _ __
  / _ \ / | \ \
 | (_) | |_| | |
  \__, |_/ \_| |
    /_/     НИКС
```

**Система готова к использованию! 🚀**
