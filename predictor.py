"""
Модуль прогнозирования загруженности помещения (НИКС система)
Использует временные ряды для прогноза на 10, 30 и 60 минут
"""

import numpy as np
from collections import deque
from datetime import datetime, timedelta
import json


class LoadPredictor:
    """Предиктор загруженности помещения"""
    
    def __init__(self, history_size=3600):  # 1 час история
        """
        Args:
            history_size: размер истории (в секундах)
        """
        self.history_size = history_size
        
        # История количества людей (timestamp, count)
        self.people_count_history = deque(maxlen=history_size)
        
        # История загруженности (от 0 до 1)
        self.congestion_history = deque(maxlen=history_size)
        
        # Статистика по времени дня
        self.hourly_stats = {}
        
    def add_measurement(self, people_count, congestion_level, timestamp=None):
        """
        Добавить измерение
        
        Args:
            people_count: текущее количество людей
            congestion_level: уровень загруженности (0-1)
            timestamp: временная метка (по умолчанию текущее время)
        """
        if timestamp is None:
            timestamp = datetime.now()
        
        self.people_count_history.append((timestamp, people_count))
        self.congestion_history.append((timestamp, congestion_level))
        
        # Обновить статистику по часам
        hour = timestamp.hour
        if hour not in self.hourly_stats:
            self.hourly_stats[hour] = {
                'count': 0,
                'total_people': 0,
                'total_congestion': 0.0,
                'max_people': 0,
                'min_people': float('inf')
            }
        
        stats = self.hourly_stats[hour]
        stats['count'] += 1
        stats['total_people'] += people_count
        stats['total_congestion'] += congestion_level
        stats['max_people'] = max(stats['max_people'], people_count)
        stats['min_people'] = min(stats['min_people'], people_count)
    
    def predict(self, forecast_minutes=[10, 30, 60]):
        """
        Сделать прогноз на указанные периоды
        
        Args:
            forecast_minutes: список периодов для прогноза (в минутах)
        
        Returns:
            dict: прогнозы для каждого периода
        """
        if len(self.people_count_history) < 10:
            return {
                'forecasts': {
                    m: {'people_count': 0, 'confidence': 0, 'trend': 'UNKNOWN'}
                    for m in forecast_minutes
                },
                'model': 'insufficient_data'
            }
        
        forecasts = {}
        
        for minutes in forecast_minutes:
            forecast = self._forecast_period(minutes)
            forecasts[minutes] = forecast
        
        return {
            'forecasts': forecasts,
            'model': 'linear_regression',
            'generated_at': datetime.now().isoformat()
        }
    
    def _forecast_period(self, minutes):
        """
        Прогноз на определенный период
        
        Args:
            minutes: период в минутах
        
        Returns:
            dict: прогноз
        """
        # Получить последние N точек (примерно за час)
        history = list(self.people_count_history)
        
        if not history:
            return {
                'people_count': 0,
                'confidence': 0,
                'trend': 'UNKNOWN',
                'change': 0
            }
        
        # Экстрагировать только значения
        counts = np.array([count for _, count in history])
        
        # Определить тренд
        trend = self._detect_trend(counts)
        
        # Линейная регрессия
        x = np.arange(len(counts))
        z = np.polyfit(x, counts, 1)
        poly = np.poly1d(z)
        
        # Прогноз на указанный период
        # Предполагаем, что каждая точка - примерно 1 секунда
        future_point = len(counts) + minutes * 60
        predicted_count = poly(future_point)
        predicted_count = max(0, int(predicted_count))
        
        # Вычислить уверенность на основе R²
        y_pred = poly(x)
        ss_res = np.sum((counts - y_pred) ** 2)
        ss_tot = np.sum((counts - np.mean(counts)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        confidence = max(0, min(1, r_squared))
        
        # Изменение от текущего значения
        current_count = counts[-1]
        change = predicted_count - current_count
        
        return {
            'people_count': predicted_count,
            'current_count': int(current_count),
            'change': int(change),
            'confidence': float(confidence),
            'trend': trend,
            'forecast_time': (datetime.now() + timedelta(minutes=minutes)).isoformat()
        }
    
    def _detect_trend(self, counts, window=10):
        """
        Определить тренд в данных
        
        Args:
            counts: массив значений
            window: размер окна для анализа
        
        Returns:
            str: 'INCREASING', 'DECREASING', 'STABLE'
        """
        if len(counts) < window:
            return 'UNKNOWN'
        
        recent = counts[-window:]
        older = counts[-2*window:-window]
        
        recent_avg = np.mean(recent)
        older_avg = np.mean(older)
        
        change = (recent_avg - older_avg) / older_avg if older_avg > 0 else 0
        
        if change > 0.1:
            return 'INCREASING'
        elif change < -0.1:
            return 'DECREASING'
        else:
            return 'STABLE'
    
    def predict_time_range(self, start_hour, end_hour):
        """
        Прогноз для диапазона времени на основе исторических данных
        
        Args:
            start_hour: начало часа (0-23)
            end_hour: конец часа (0-23)
        
        Returns:
            dict: прогноз
        """
        predictions = {}
        
        for hour in range(start_hour, end_hour + 1):
            hour = hour % 24
            if hour in self.hourly_stats:
                stats = self.hourly_stats[hour]
                avg_people = stats['total_people'] / stats['count'] if stats['count'] > 0 else 0
                avg_congestion = stats['total_congestion'] / stats['count'] if stats['count'] > 0 else 0
                
                predictions[f'{hour:02d}:00'] = {
                    'avg_people': int(avg_people),
                    'max_people': stats['max_people'],
                    'min_people': stats['min_people'],
                    'avg_congestion': float(avg_congestion)
                }
            else:
                predictions[f'{hour:02d}:00'] = {
                    'avg_people': 0,
                    'max_people': 0,
                    'min_people': 0,
                    'avg_congestion': 0.0
                }
        
        return predictions
    
    def get_statistics(self):
        """
        Получить общую статистику
        
        Returns:
            dict: статистика
        """
        if not self.people_count_history:
            return {
                'current_people': 0,
                'average_people': 0,
                'max_people': 0,
                'min_people': 0,
                'total_measurements': 0
            }
        
        counts = np.array([count for _, count in self.people_count_history])
        
        return {
            'current_people': int(counts[-1]),
            'average_people': int(np.mean(counts)),
            'max_people': int(np.max(counts)),
            'min_people': int(np.min(counts)),
            'median_people': int(np.median(counts)),
            'std_people': float(np.std(counts)),
            'total_measurements': len(self.people_count_history)
        }
    
    def reset(self):
        """Сбросить данные"""
        self.people_count_history.clear()
        self.congestion_history.clear()
        self.hourly_stats.clear()


class SeasonalPredictor:
    """Прогнозировщик с учетом сезонности"""
    
    def __init__(self):
        # Хранить паттерны для разных дней недели
        self.weekday_patterns = {i: deque(maxlen=100) for i in range(7)}
        self.hour_patterns = {i: deque(maxlen=100) for i in range(24)}
        
    def add_pattern(self, hour, weekday, people_count):
        """Добавить паттерн"""
        self.weekday_patterns[weekday].append(people_count)
        self.hour_patterns[hour].append(people_count)
    
    def predict_based_on_patterns(self, hour, weekday):
        """
        Прогноз на основе паттернов
        
        Args:
            hour: текущий час (0-23)
            weekday: день недели (0-6, где 0 = понедельник)
        
        Returns:
            dict: прогноз
        """
        hour_data = list(self.hour_patterns[hour])
        weekday_data = list(self.weekday_patterns[weekday])
        
        if not hour_data or not weekday_data:
            return None
        
        # Взвешенный прогноз
        hour_avg = np.mean(hour_data)
        weekday_avg = np.mean(weekday_data)
        
        # 60% - час, 40% - день недели
        predicted = 0.6 * hour_avg + 0.4 * weekday_avg
        
        return {
            'predicted_people': int(predicted),
            'hour_trend': float(hour_avg),
            'weekday_trend': float(weekday_avg),
            'confidence': min(1.0, (len(hour_data) + len(weekday_data)) / 40.0)
        }


class RecommendationEngine:
    """Генератор рекомендаций на основе прогнозов"""
    
    @staticmethod
    def get_recommendations(forecast, current_people, current_congestion):
        """
        Получить рекомендации для посетителей и управления
        
        Args:
            forecast: результаты прогноза
            current_people: текущее количество людей
            current_congestion: текущий уровень загруженности
        
        Returns:
            dict: рекомендации
        """
        recommendations = {
            'for_visitors': [],
            'for_management': [],
            'alerts': [],
            'best_visit_time': None
        }
        
        # Рекомендации для посетителей
        if current_congestion > 0.8:
            recommendations['alerts'].append({
                'level': 'CRITICAL',
                'message': 'Помещение переполнено. Рекомендуется вернуться позже.'
            })
            recommendations['for_visitors'].append(
                'Сейчас очень многолюдно. Лучше вернуться через 30-60 минут.'
            )
        elif current_congestion > 0.6:
            recommendations['alerts'].append({
                'level': 'HIGH',
                'message': 'Помещение загруженo. Подождите рекомендуемое время.'
            })
            recommendations['for_visitors'].append(
                'Помещение загруженo. Рекомендуем посетить через 30 минут.'
            )
        else:
            recommendations['for_visitors'].append(
                'Сейчас хороший момент для посещения!'
            )
        
        # Рекомендации для управления
        if current_congestion > 0.7:
            recommendations['for_management'].extend([
                'Активировать дополнительные выходы',
                'Увеличить персонал',
                'Включить системы вентиляции'
            ])
        
        if len(forecast.get('forecasts', {}).get('10', {})) > 0:
            forecast_10 = forecast['forecasts']['10']
            if forecast_10.get('trend') == 'INCREASING':
                recommendations['for_management'].append(
                    'Ожидается рост нагрузки. Подготовиться.'
                )
        
        return recommendations
