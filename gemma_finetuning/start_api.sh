#!/bin/bash

echo "🚀 Запуск API сервера для тестирования модели"
echo "=============================================="
echo ""
echo "⏳ Модель загружается (1-2 минуты)..."
echo ""

cd /home/zarina/Work/RPA/gemma_finetuning
conda run -n rpa python api_server.py




