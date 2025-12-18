#!/bin/bash
# НИКС - Быстрый запуск

echo "╔════════════════════════════════════════════════════════════╗"
echo "║                                                            ║"
echo "║   НИКС - Система мониторинга загруженности помещений      ║"
echo "║                                                            ║"
echo "║   v1.0.0 - Декабрь 2024                                   ║"
echo "║                                                            ║"
echo "╚════════════════════════════════════════════════════════════╝"
echo ""

# Проверить Python
echo "✓ Проверка окружения..."
if ! command -v python3 &> /dev/null; then
    echo "✗ Python3 не найден. Пожалуйста, установите Python 3.8+"
    exit 1
fi

python_version=$(python3 --version | cut -d' ' -f2)
echo "✓ Python версия: $python_version"

# Проверить зависимости
echo ""
echo "✓ Проверка зависимостей..."
if [ ! -d ".venv" ]; then
    echo "  → Создание виртуального окружения..."
    python3 -m venv .venv
fi

source .venv/bin/activate

# Установить зависимости если нужно
if ! python3 -c "import flask" 2>/dev/null; then
    echo "  → Установка зависимостей..."
    pip install -r requirements.txt > /dev/null 2>&1
fi

echo "✓ Зависимости установлены"

# Проверить модели
echo ""
echo "✓ Проверка моделей..."
if [ ! -f "models/MobileNetSSD_deploy.caffemodel" ]; then
    echo "✗ Модель MobileNetSSD не найдена!"
    echo "  Загрузите её отсюда: https://github.com/chuanqi305/MobileNet-SSD"
    exit 1
fi
echo "✓ Модели найдены"

# Создать необходимые папки
echo ""
echo "✓ Создание директорий..."
mkdir -p snapshots recordings logs

# Запустить приложение
echo ""
echo "╔════════════════════════════════════════════════════════════╗"
echo "║                                                            ║"
echo "║   🚀 Запуск НИКС...                                        ║"
echo "║                                                            ║"
echo "║   Откройте браузер: http://localhost:5000                 ║"
echo "║                                                            ║"
echo "╚════════════════════════════════════════════════════════════╝"
echo ""

python3 app.py
