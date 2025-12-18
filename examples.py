#!/usr/bin/env python3
"""
Примеры использования API системы НИКС
Демонстрирует основные возможности и интеграцию
"""

import requests
import json
import time
from datetime import datetime

# URL базового сервера
BASE_URL = "http://localhost:5000"


def print_section(title):
    """Вывести заголовок секции"""
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}\n")


def example_health_check():
    """Пример 1: Проверка работоспособности системы"""
    print_section("Пример 1: Проверка работоспособности")
    
    try:
        response = requests.get(f"{BASE_URL}/health")
        data = response.json()
        
        print(f"✓ Статус: {data['status']}")
        print(f"✓ Модель загружена: {data['model_loaded']}")
        print(f"✓ Детекция активна: {data['is_running']}")
        print(f"✓ Время: {data['timestamp']}")
        
    except Exception as e:
        print(f"✗ Ошибка: {e}")


def example_start_detection():
    """Пример 2: Запуск детекции"""
    print_section("Пример 2: Запуск детекции")
    
    try:
        response = requests.post(f"{BASE_URL}/start_detection")
        data = response.json()
        
        print(f"Статус: {data['status']}")
        print(f"Сообщение: {data['message']}")
        
        time.sleep(3)  # Дождаться запуска
        
    except Exception as e:
        print(f"✗ Ошибка: {e}")


def example_get_current_status():
    """Пример 3: Получить текущий статус"""
    print_section("Пример 3: Текущий статус системы")
    
    try:
        response = requests.get(f"{BASE_URL}/get_status")
        data = response.json()
        
        print(f"Детекция активна: {data['is_running']}")
        print(f"FPS: {data['fps']}")
        print(f"Людей сейчас: {data['people_count']}")
        print(f"Максимум за сессию: {data['max_people']}")
        print(f"Всего обработано кадров: {data['total_detections']}")
        print(f"Длительность сессии: {data['session_time']} сек")
        
    except Exception as e:
        print(f"✗ Ошибка: {e}")


def example_get_heatmap():
    """Пример 4: Получить данные тепловой карты"""
    print_section("Пример 4: Данные тепловой карты")
    
    try:
        response = requests.get(f"{BASE_URL}/get_heatmap")
        data = response.json()
        
        if data['status'] == 'success':
            print(f"Уровень загруженности: {data['congestion_level']*100:.1f}%")
            print(f"Количество горячих точек: {len(data['hotspots'])}")
            print(f"Всего людей: {data['total_people']}")
            
            print("\nДанные по зонам (3×3 сетка):")
            zones = data['zones']
            print(f"  Верхний ряд:   {zones['top_left']:.1f} | {zones['top_center']:.1f} | {zones['top_right']:.1f}")
            print(f"  Средний ряд:   {zones['middle_left']:.1f} | {zones['middle_center']:.1f} | {zones['middle_right']:.1f}")
            print(f"  Нижний ряд:    {zones['bottom_left']:.1f} | {zones['bottom_center']:.1f} | {zones['bottom_right']:.1f}")
            
            if data['hotspots']:
                print("\nТоп 3 горячих точки:")
                for i, hotspot in enumerate(data['hotspots'][:3], 1):
                    print(f"  {i}. Позиция ({hotspot['x']}, {hotspot['y']}) - интенсивность: {hotspot['intensity']:.1f}")
        else:
            print(f"Ошибка: {data.get('message', 'Unknown error')}")
            
    except Exception as e:
        print(f"✗ Ошибка: {e}")


def example_predict_load():
    """Пример 5: Получить прогноз загруженности"""
    print_section("Пример 5: Прогноз загруженности")
    
    try:
        response = requests.get(f"{BASE_URL}/predict_load")
        data = response.json()
        
        if data['status'] == 'success':
            print(f"Текущая загруженность: {data['current_people']} человек")
            print(f"Уровень загруженности: {data['current_congestion']*100:.1f}%\n")
            
            forecasts = data['forecast']['forecasts']
            
            for period, forecast in forecasts.items():
                print(f"Прогноз на {period} минут:")
                print(f"  Ожидаемо: {forecast['people_count']} человек")
                print(f"  Текущее: {forecast['current_count']} человек")
                print(f"  Изменение: {forecast['change']:+d} человек")
                print(f"  Тренд: {forecast['trend']}")
                print(f"  Уверенность: {forecast['confidence']*100:.1f}%\n")
            
            # Показать рекомендации
            if data['recommendations']:
                print("Рекомендации:")
                recs = data['recommendations']
                
                if recs.get('alerts'):
                    for alert in recs['alerts']:
                        print(f"  ⚠️ [{alert['level']}] {alert['message']}")
                
                if recs.get('for_visitors'):
                    for rec in recs['for_visitors']:
                        print(f"  👤 {rec}")
                
                if recs.get('for_management'):
                    print("  ⚙️ Рекомендации управлению:")
                    for rec in recs['for_management']:
                        print(f"    - {rec}")
        else:
            print(f"Ошибка: {data.get('message', 'Unknown error')}")
            
    except Exception as e:
        print(f"✗ Ошибка: {e}")


def example_get_risk_zones():
    """Пример 6: Получить рисковые зоны"""
    print_section("Пример 6: Рисковые зоны")
    
    try:
        response = requests.get(f"{BASE_URL}/get_risk_zones")
        data = response.json()
        
        if data['status'] == 'success':
            print(f"Количество рисковых зон: {len(data['risk_zones'])}")
            print(f"Количество критических зон: {data['alerts']}")
            print(f"Тренд загруженности: {data['trend']}\n")
            
            if data['risk_zones']:
                print("Обнаруженные рисковые зоны:")
                for i, zone in enumerate(data['risk_zones'], 1):
                    print(f"  Зона {i}:")
                    print(f"    Позиция: ({zone['position'][0]}, {zone['position'][1]})")
                    print(f"    Статус: {zone['status']}")
                    print(f"    Интенсивность: {zone['intensity']:.1f}")
                    print(f"    Загруженность: {zone['congestion_level']*100:.1f}%")
            else:
                print("✓ Рисковых зон не обнаружено")
        else:
            print(f"Ошибка: {data.get('message', 'Unknown error')}")
            
    except Exception as e:
        print(f"✗ Ошибка: {e}")


def example_get_hourly_forecast():
    """Пример 7: Получить почасовой прогноз"""
    print_section("Пример 7: Почасовой прогноз")
    
    try:
        response = requests.get(f"{BASE_URL}/get_hourly_forecast")
        data = response.json()
        
        if data['status'] == 'success':
            print("Прогноз на следующие 8 часов:\n")
            print("Время   | Средн. люд. | Макс. люд. | Мин. люд. | Загруженность")
            print("-" * 70)
            
            for time_str, forecast in sorted(data['hourly_forecast'].items()):
                avg = forecast['avg_people']
                max_p = forecast['max_people']
                min_p = forecast['min_people']
                congestion = forecast['avg_congestion']
                
                print(f"{time_str:7} | {avg:11} | {max_p:10} | {min_p:9} | {congestion*100:6.1f}%")
        else:
            print(f"Ошибка: {data.get('message', 'Unknown error')}")
            
    except Exception as e:
        print(f"✗ Ошибка: {e}")


def example_get_movement_vectors():
    """Пример 8: Получить векторы движения"""
    print_section("Пример 8: Векторы движения людей")
    
    try:
        response = requests.get(f"{BASE_URL}/get_movement_vectors")
        data = response.json()
        
        if data['status'] == 'success':
            movements = data['movements']
            print(f"Отслеживается {len(movements)} человек\n")
            
            for person_id, movement in list(movements.items())[:5]:  # Показать первых 5
                print(f"Человек ID {person_id}:")
                print(f"  Начало: {movement['start']}")
                print(f"  Конец: {movement['end']}")
                print(f"  Скорость: {movement['speed']:.1f} пикс/сек")
                print()
        else:
            print(f"Ошибка: {data.get('message', 'Unknown error')}")
            
    except Exception as e:
        print(f"✗ Ошибка: {e}")


def example_get_performance_metrics():
    """Пример 9: Получить метрики производительности"""
    print_section("Пример 9: Метрики производительности")
    
    try:
        response = requests.get(f"{BASE_URL}/get_performance_metrics")
        data = response.json()
        
        if data['status'] == 'success':
            metrics = data['metrics']
            stats = metrics['statistics']
            
            print(f"Текущая занятость: {metrics['current_occupancy']} человек")
            print(f"FPS: {metrics['fps']}")
            print(f"Длительность сессии: {metrics['session_duration']} сек")
            
            if 'congestion' in metrics:
                print(f"Уровень загруженности: {metrics['congestion']*100:.1f}%")
            
            print(f"\nСтатистика:")
            print(f"  Среднее количество: {stats['average_people']} человек")
            print(f"  Максимум: {stats['max_people']} человек")
            print(f"  Минимум: {stats['min_people']} человек")
            print(f"  Медиана: {stats['median_people']} человек")
            print(f"  Стандартное отклонение: {stats['std_people']:.2f}")
            print(f"  Всего измерений: {stats['total_measurements']}")
        else:
            print(f"Ошибка: {data.get('message', 'Unknown error')}")
            
    except Exception as e:
        print(f"✗ Ошибка: {e}")


def example_niks_status():
    """Пример 10: Получить общий статус НИКС"""
    print_section("Пример 10: Статус компонентов НИКС")
    
    try:
        response = requests.get(f"{BASE_URL}/niks_status")
        data = response.json()
        
        print(f"Система работает: {data['system_running']}")
        print(f"Тепловая карта: {'✓ Включена' if data['heatmap_enabled'] else '✗ Отключена'}")
        print(f"Прогнозирование: {'✓ Включено' if data['prediction_enabled'] else '✗ Отключено'}")
        print(f"Обнаружение рисков: {'✓ Включено' if data['risk_detection_enabled'] else '✗ Отключено'}")
        print(f"\nТекущее количество людей: {data['current_people']}")
        
        print(f"\nКомпоненты:")
        components = data['components']
        print(f"  Тепловая карта: {'✓ Инициализирована' if components['heatmap'] else '✗ Не инициализирована'}")
        print(f"  Предиктор: {'✓ Инициализирован' if components['predictor'] else '✗ Не инициализирован'}")
        print(f"  Детектор рисков: {'✓ Инициализирован' if components['risk_detector'] else '✗ Не инициализирован'}")
        
        if 'heatmap_data' in data:
            hm = data['heatmap_data']
            print(f"\nДанные тепловой карты:")
            print(f"  Загруженность: {hm['congestion']*100:.1f}%")
        
    except Exception as e:
        print(f"✗ Ошибка: {e}")


def example_stop_detection():
    """Пример 11: Остановка детекции"""
    print_section("Пример 11: Остановка детекции")
    
    try:
        response = requests.post(f"{BASE_URL}/stop_detection")
        data = response.json()
        
        print(f"Статус: {data['status']}")
        print(f"Сообщение: {data['message']}")
        
    except Exception as e:
        print(f"✗ Ошибка: {e}")


def interactive_loop():
    """Интерактивный цикл для мониторинга в реальном времени"""
    print_section("Интерактивный мониторинг (Ctrl+C для выхода)")
    
    try:
        while True:
            # Получить текущие данные
            response = requests.get(f"{BASE_URL}/get_status")
            status = response.json()
            
            response = requests.get(f"{BASE_URL}/get_heatmap")
            heatmap = response.json()
            
            response = requests.get(f"{BASE_URL}/predict_load")
            forecast = response.json()
            
            # Вывести информацию
            print(f"\r[{datetime.now().strftime('%H:%M:%S')}] ", end="")
            print(f"People: {status['people_count']:3d} | ", end="")
            print(f"FPS: {status['fps']:3d} | ", end="")
            
            if heatmap['status'] == 'success':
                print(f"Congestion: {heatmap['congestion_level']*100:5.1f}% | ", end="")
            
            if forecast['status'] == 'success':
                f10 = forecast['forecast']['forecasts']['10']
                print(f"Forecast(10m): {f10['people_count']:3d} ", end="")
            
            time.sleep(1)
            
    except KeyboardInterrupt:
        print("\n\nМониторинг остановлен")


def main():
    """Главная функция"""
    print("\n" + "=" * 60)
    print("  НИКС - Примеры использования API")
    print("=" * 60)
    
    examples = [
        ("1", "Проверка работоспособности", example_health_check),
        ("2", "Запуск детекции", example_start_detection),
        ("3", "Текущий статус", example_get_current_status),
        ("4", "Данные тепловой карты", example_get_heatmap),
        ("5", "Прогноз загруженности", example_predict_load),
        ("6", "Рисковые зоны", example_get_risk_zones),
        ("7", "Почасовой прогноз", example_get_hourly_forecast),
        ("8", "Векторы движения", example_get_movement_vectors),
        ("9", "Метрики производительности", example_get_performance_metrics),
        ("10", "Статус компонентов", example_niks_status),
        ("11", "Остановка детекции", example_stop_detection),
        ("M", "Интерактивный мониторинг", interactive_loop),
        ("X", "Выход", None),
    ]
    
    print("\nДоступные примеры:\n")
    for key, desc, _ in examples:
        if key != "X":
            print(f"  {key:2} - {desc}")
        else:
            print(f"  {key:2} - {desc}")
    
    print("\nВыберите номер примера: ", end="")
    choice = input().strip().upper()
    
    for key, _, func in examples:
        if key == choice:
            if func is None:
                print("До свидания!")
                return
            func()
            break
    else:
        print(f"Неизвестный выбор: {choice}")
        return
    
    input("\n\nНажмите Enter для продолжения...")


if __name__ == "__main__":
    main()
