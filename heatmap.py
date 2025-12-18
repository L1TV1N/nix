"""
Модуль для работы с тепловой картой помещения (НИКС система)
Генерирует интерактивные тепловые карты на основе координат обнаруженных людей
"""

import cv2
import numpy as np
from collections import deque, defaultdict
import time
from datetime import datetime, timedelta


class HeatmapGenerator:
    """Генератор тепловых карт для визуализации плотности людей"""
    
    def __init__(self, frame_width, frame_height, grid_size=32, decay_factor=0.95):
        """
        Args:
            frame_width: ширина кадра
            frame_height: высота кадра
            grid_size: размер ячейки сетки для тепловой карты
            decay_factor: коэффициент затухания старых данных (0-1)
        """
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.grid_size = grid_size
        self.decay_factor = decay_factor
        
        # Размер сетки тепловой карты
        self.grid_height = (frame_height + grid_size - 1) // grid_size
        self.grid_width = (frame_width + grid_size - 1) // grid_size
        
        # Аккумулятор для тепловой карты
        self.heatmap = np.zeros((self.grid_height, self.grid_width), dtype=np.float32)
        
        # История координат (для анализа движения)
        self.position_history = defaultdict(lambda: deque(maxlen=30))
        
        # Текущие координаты людей
        self.current_positions = {}
        
        # Статистика по зонам
        self.zone_stats = defaultdict(int)
        
    def add_detection(self, person_id, bbox, center):
        """
        Добавить обнаруженного человека в тепловую карту
        
        Args:
            person_id: уникальный ID человека
            bbox: (x1, y1, x2, y2) координаты боундинг-бокса
            center: (cx, cy) центр обнаруженного человека
        """
        cx, cy = center
        
        # Обновить текущее положение
        self.current_positions[person_id] = (cx, cy)
        
        # Добавить в историю
        self.position_history[person_id].append((cx, cy, time.time()))
        
        # Добавить точку в тепловую карту с гауссовым размытием
        grid_x = min(int(cx // self.grid_size), self.grid_width - 1)
        grid_y = min(int(cy // self.grid_size), self.grid_height - 1)
        
        # Добавить гауссово размытие вокруг точки
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                gy = grid_y + dy
                gx = grid_x + dx
                
                if 0 <= gy < self.grid_height and 0 <= gx < self.grid_width:
                    # Гауссов вес
                    distance = np.sqrt(dx**2 + dy**2)
                    weight = np.exp(-(distance**2) / 2.0)
                    self.heatmap[gy, gx] += weight
    
    def update_heatmap(self):
        """Обновить тепловую карту с затуханием старых данных"""
        self.heatmap *= self.decay_factor
        self.heatmap = np.clip(self.heatmap, 0, 255)
    
    def get_heatmap_image(self):
        """
        Получить визуальное представление тепловой карты
        
        Returns:
            ndarray: RGB изображение тепловой карты
        """
        # Нормализовать тепловую карту (0-255)
        heatmap_normalized = (self.heatmap / np.max(self.heatmap) * 255).astype(np.uint8) \
            if np.max(self.heatmap) > 0 else np.zeros_like(self.heatmap, dtype=np.uint8)
        
        # Увеличить размер до исходного размера кадра
        heatmap_resized = cv2.resize(
            heatmap_normalized,
            (self.frame_width, self.frame_height),
            interpolation=cv2.INTER_LINEAR
        )
        
        # Применить colormap
        heatmap_color = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
        
        return heatmap_color
    
    def overlay_heatmap(self, frame, alpha=0.6):
        """
        Наложить тепловую карту на исходный кадр
        
        Args:
            frame: исходный кадр
            alpha: прозрачность тепловой карты (0-1)
        
        Returns:
            ndarray: кадр с наложенной тепловой картой
        """
        heatmap_color = self.get_heatmap_image()
        
        # Убедиться что размеры совпадают
        frame_h, frame_w = frame.shape[:2]
        heatmap_h, heatmap_w = heatmap_color.shape[:2]
        
        if (frame_h, frame_w) != (heatmap_h, heatmap_w):
            # Переразмеровать тепловую карту к размеру кадра
            heatmap_color = cv2.resize(heatmap_color, (frame_w, frame_h), interpolation=cv2.INTER_LINEAR)
        
        # Наложить с прозрачностью
        result = cv2.addWeighted(frame, 1 - alpha, heatmap_color, alpha, 0)
        
        return result
    
    def get_zone_heatmap(self):
        """
        Получить тепловую карту по зонам помещения
        
        Returns:
            dict: статистика по зонам
        """
        zones = {
            'top_left': 0,
            'top_center': 0,
            'top_right': 0,
            'middle_left': 0,
            'middle_center': 0,
            'middle_right': 0,
            'bottom_left': 0,
            'bottom_center': 0,
            'bottom_right': 0
        }
        
        h, w = self.heatmap.shape
        h_third = h // 3
        w_third = w // 3
        
        # Разделить на 9 зон
        zones['top_left'] = float(np.sum(self.heatmap[:h_third, :w_third]))
        zones['top_center'] = float(np.sum(self.heatmap[:h_third, w_third:2*w_third]))
        zones['top_right'] = float(np.sum(self.heatmap[:h_third, 2*w_third:]))
        
        zones['middle_left'] = float(np.sum(self.heatmap[h_third:2*h_third, :w_third]))
        zones['middle_center'] = float(np.sum(self.heatmap[h_third:2*h_third, w_third:2*w_third]))
        zones['middle_right'] = float(np.sum(self.heatmap[h_third:2*h_third, 2*w_third:]))
        
        zones['bottom_left'] = float(np.sum(self.heatmap[2*h_third:, :w_third]))
        zones['bottom_center'] = float(np.sum(self.heatmap[2*h_third:, w_third:2*w_third]))
        zones['bottom_right'] = float(np.sum(self.heatmap[2*h_third:, 2*w_third:]))
        
        return zones
    
    def get_congestion_level(self):
        """
        Определить уровень загруженности (от 0 до 1)
        
        Returns:
            float: коэффициент загруженности
        """
        max_heat = np.max(self.heatmap) if np.max(self.heatmap) > 0 else 1.0
        congestion = min(1.0, max_heat / 50.0)  # Нормализировано к 50 max
        
        return congestion
    
    def get_movement_vectors(self, min_history=5):
        """
        Получить векторы движения людей
        
        Args:
            min_history: минимальная длина истории для анализа
        
        Returns:
            dict: векторы движения по ID людей
        """
        movements = {}
        
        for person_id, history in self.position_history.items():
            if len(history) >= min_history:
                # Взять первую и последнюю позицию
                x1, y1, t1 = history[0]
                x2, y2, t2 = history[-1]
                
                # Вычислить вектор движения
                dt = t2 - t1 if t2 > t1 else 1.0
                vx = (x2 - x1) / dt if dt > 0 else 0
                vy = (y2 - y1) / dt if dt > 0 else 0
                
                movements[person_id] = {
                    'start': (x1, y1),
                    'end': (x2, y2),
                    'velocity': (vx, vy),
                    'speed': np.sqrt(vx**2 + vy**2)
                }
        
        return movements
    
    def get_hotspots(self, threshold_percentile=75):
        """
        Найти горячие точки (наиболее посещаемые зоны)
        
        Args:
            threshold_percentile: процентиль для определения горячих точек
        
        Returns:
            list: список координат горячих точек [(x, y), ...]
        """
        threshold = np.percentile(self.heatmap, threshold_percentile)
        hotspots = []
        
        # Найти ячейки выше порога
        hot_cells = np.argwhere(self.heatmap >= threshold)
        
        for cell_y, cell_x in hot_cells:
            # Конвертировать координаты сетки в пиксели
            px = cell_x * self.grid_size + self.grid_size // 2
            py = cell_y * self.grid_size + self.grid_size // 2
            hotspots.append((px, py, float(self.heatmap[cell_y, cell_x])))
        
        return sorted(hotspots, key=lambda x: x[2], reverse=True)
    
    def reset(self):
        """Сбросить тепловую карту"""
        self.heatmap.fill(0)
        self.position_history.clear()
        self.current_positions.clear()
        self.zone_stats.clear()


class RiskZoneDetector:
    """Детектор рисковых зон в помещении"""
    
    def __init__(self, frame_width, frame_height):
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.congestion_history = deque(maxlen=60)  # Последние 60 измерений
        
    def detect_risk_zones(self, heatmap, threshold=0.7):
        """
        Обнаружить рисковые зоны на основе тепловой карты
        
        Args:
            heatmap: объект HeatmapGenerator
            threshold: порог для определения риска (0-1)
        
        Returns:
            list: список рисковых зон
        """
        risk_zones = []
        hotspots = heatmap.get_hotspots(threshold_percentile=80)
        
        congestion = heatmap.get_congestion_level()
        self.congestion_history.append(congestion)
        
        # Если загруженность выше порога и есть горячие точки
        if congestion >= threshold:
            for px, py, intensity in hotspots[:5]:  # Топ 5 горячих точек
                risk_zones.append({
                    'position': (px, py),
                    'intensity': float(intensity),
                    'congestion_level': congestion,
                    'status': self._get_risk_status(congestion)
                })
        
        return risk_zones
    
    def _get_risk_status(self, congestion):
        """Получить статус риска"""
        if congestion >= 0.9:
            return 'CRITICAL'
        elif congestion >= 0.7:
            return 'HIGH'
        elif congestion >= 0.5:
            return 'MEDIUM'
        else:
            return 'LOW'
    
    def get_trend(self):
        """Получить тренд загруженности"""
        if len(self.congestion_history) < 2:
            return 'STABLE'
        
        recent = list(self.congestion_history)[-10:]
        avg_recent = np.mean(recent)
        avg_prev = np.mean(list(self.congestion_history)[-20:-10]) if len(self.congestion_history) >= 20 else avg_recent
        
        change = avg_recent - avg_prev
        
        if change > 0.1:
            return 'INCREASING'
        elif change < -0.1:
            return 'DECREASING'
        else:
            return 'STABLE'


class InteractiveHeatmapUI:
    """Интерактивный UI для работы с тепловой картой"""
    
    def __init__(self, heatmap_generator):
        self.heatmap = heatmap_generator
        self.selected_zone = None
        self.show_zones = True
        self.show_vectors = False
        
    def draw_interactive_heatmap(self, frame):
        """
        Нарисовать интерактивную тепловую карту на кадре
        
        Args:
            frame: исходный кадр
        
        Returns:
            ndarray: кадр с нарисованной тепловой картой
        """
        result = self.heatmap.overlay_heatmap(frame, alpha=0.5)
        
        if self.show_zones:
            result = self._draw_zones(result)
        
        if self.show_vectors:
            result = self._draw_movement_vectors(result)
        
        # Нарисовать горячие точки
        hotspots = self.heatmap.get_hotspots(threshold_percentile=80)
        for px, py, intensity in hotspots[:5]:
            # Размер точки зависит от интенсивности
            size = max(5, int(intensity / 5))
            cv2.circle(result, (px, py), size, (0, 255, 0), -1)
            cv2.circle(result, (px, py), size, (0, 0, 255), 2)
        
        return result
    
    def _draw_zones(self, frame):
        """Нарисовать зоны помещения"""
        h, w = frame.shape[:2]
        
        # Нарисовать сетку 3x3
        h_third = h // 3
        w_third = w // 3
        
        color = (100, 100, 100)
        thickness = 2
        
        # Вертикальные линии
        cv2.line(frame, (w_third, 0), (w_third, h), color, thickness)
        cv2.line(frame, (2 * w_third, 0), (2 * w_third, h), color, thickness)
        
        # Горизонтальные линии
        cv2.line(frame, (0, h_third), (w, h_third), color, thickness)
        cv2.line(frame, (0, 2 * h_third), (w, 2 * h_third), color, thickness)
        
        return frame
    
    def _draw_movement_vectors(self, frame):
        """Нарисовать векторы движения"""
        movements = self.heatmap.get_movement_vectors()
        
        for person_id, movement in movements.items():
            start = movement['start']
            end = movement['end']
            speed = movement['speed']
            
            # Цвет зависит от скорости
            if speed > 50:
                color = (0, 0, 255)  # Красный - быстро
            elif speed > 20:
                color = (0, 165, 255)  # Оранжевый - средне
            else:
                color = (0, 255, 0)  # Зеленый - медленно
            
            # Нарисовать вектор
            cv2.arrowedLine(
                frame,
                (int(start[0]), int(start[1])),
                (int(end[0]), int(end[1])),
                color,
                2,
                tipLength=0.3
            )
        
        return frame
