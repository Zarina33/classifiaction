# 🚀 Быстрый старт: Обучение на merged_transfers.txt

**Статус:** ✅ Данные подготовлены, готово к обучению!

---

## ⚡ СУПЕР-БЫСТРЫЙ СТАРТ (для нетерпеливых)

```bash
cd /home/zarina/Work/RPA/gemma_finetuning
conda activate rpa
python scripts/train_qlora.py
```

**Время:** 1-2 дня  
**Результат:** Обученная модель в `models/gemma_qlora_TIMESTAMP/`

---

## 📊 ЧТО У НАС ЕСТЬ

### Новый датасет: merged_transfers.txt

**Данные подготовлены! ✅**
```
data/
├── train.jsonl   - 73,010 примеров
├── val.jsonl     - 15,645 примеров
├── test.jsonl    - 15,645 примеров
└── metadata.json - Метаданные
```

**Статистика:**
- **Всего примеров:** 104,300 (после очистки от дубликатов)
- **Классов (OperCode):** 55
- **Дисбаланс:** ~2,810x (лучше, чем 12,673x в старом датасете!)
- **Топ-3 класса:** 10151 (27%), 80101 (21%), 21601 (19%)

### Предыдущее обучение (для сравнения)

**Датасет:** final_dataset.csv (388k примеров, 72 класса)

**Результаты:**
- Accuracy: 78.1%
- F1 Macro: 49.9% ⚠️ (плохо для редких классов)
- F1 Weighted: 77.3%

**Проблема:** Модель плохо справляется с редкими классами из-за сильного дисбаланса.

---

## 🎯 ОЖИДАЕМЫЕ РЕЗУЛЬТАТЫ НА НОВОМ ДАТАСЕТЕ

**Прогноз (с учетом лучшего баланса):**
- Accuracy: 80-88% 
- **F1 Macro: 60-75%** ⬆️ (улучшение на 10-25 п.п.!)
- F1 Weighted: 78-86%

**Почему лучше?**
- Меньше дисбаланс классов (2,810x vs 12,673x)
- Меньше классов (55 vs 72) - легче обучить
- Качественнее данные (удалены дубликаты)

---

## 🔧 ТРИ СЦЕНАРИЯ ЗАПУСКА

### 1️⃣ Стандартный (рекомендуется)

**Без изменений, используйте настройки по умолчанию:**

```bash
cd /home/zarina/Work/RPA/gemma_finetuning
conda activate rpa
python scripts/train_qlora.py
```

**Параметры:**
- Epochs: 3
- Learning rate: 2e-4
- Batch size: 1 x 16 accumulation = 16 effective
- Max seq length: 384

**Время:** ~18-24 часа

---

### 2️⃣ Улучшенный (больше epochs)

**Для лучшего качества - рекомендуется т.к. данных меньше:**

Откройте `scripts/train_qlora.py` и измените:

```python
# Строка 63
NUM_EPOCHS = 5  # было 3
```

```bash
python scripts/train_qlora.py
```

**Время:** ~30-40 часов  
**Ожидаемое улучшение:** +2-5% F1 Macro

---

### 3️⃣ Быстрый тест (для проверки)

**Для быстрой проверки, что все работает:**

```python
# В train_qlora.py
NUM_EPOCHS = 1
MAX_STEPS = 100  # добавьте эту строку в TrainingArguments
```

**Время:** ~1-2 часа  
**Цель:** Проверить, что нет ошибок, GPU работает

---

## 📊 МОНИТОРИНГ

### Терминал 1: Обучение
```bash
cd /home/zarina/Work/RPA/gemma_finetuning
python scripts/train_qlora.py
```

Смотрите на:
- `loss` - должен снижаться (начало 3-5, конец 0.3-0.8)
- `eval_f1_macro` - должен расти (цель > 0.60)
- `GPU Memory` - должно быть ~14-15 GB

### Терминал 2: TensorBoard
```bash
cd /home/zarina/Work/RPA/gemma_finetuning
tensorboard --logdir=logs/
```

Откройте: http://localhost:6006

Смотрите графики:
- Training loss ↘️
- Eval F1 Macro ↗️
- Learning rate

### Терминал 3: GPU мониторинг
```bash
watch -n 1 nvidia-smi
```

Проверяйте:
- GPU Utilization: должно быть 70-100%
- Memory: 14-15 GB из 16 GB
- Temperature: < 85°C

---

## ✅ ЧТО ДЕЛАТЬ ПОСЛЕ ОБУЧЕНИЯ

### 1. Быстрая оценка (~3 часа)

```bash
# В scripts/evaluate.py строка 203 установите:
SAMPLE_SIZE = 1000

python scripts/evaluate.py
```

**Если результат > 80% accuracy** → хорошо! Переходите к шагу 2.

### 2. Тестирование модели

```bash
python scripts/inference.py
```

Попробуйте примеры:
```
1. TRANSFER OF FUNDS TO OWN ACCOUNT
2. PURCHASE OF GOODS
3. OPLATA ZA TRANSPORTNYE USLUGI
```

### 3. Полная оценка (~14 часов)

```bash
# В scripts/evaluate.py строка 203:
SAMPLE_SIZE = 5000

python scripts/evaluate.py
```

### 4. Запуск API (опционально)

```bash
python api_server.py
```

Тестируйте через curl или браузер: http://localhost:8000

---

## 🐛 РЕШЕНИЕ ПРОБЛЕМ

### ❌ CUDA Out of Memory

**В `scripts/train_qlora.py` измените:**
```python
BATCH_SIZE = 1
MAX_SEQ_LENGTH = 256  # было 384
GRADIENT_ACCUMULATION = 16
```

### ❌ GPU не используется (Utilization = 0%)

```bash
# Проверьте CUDA
python -c "import torch; print(torch.cuda.is_available())"

# Если False, переустановите PyTorch
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

### ❌ Loss = NaN или не снижается

**В `scripts/train_qlora.py` измените:**
```python
LEARNING_RATE = 1e-4  # было 2e-4
```

### ❌ Модель переобучается (eval_loss >> train_loss)

```python
WEIGHT_DECAY = 0.01  # было 0.001
NUM_EPOCHS = 2  # вместо 3
```

---

## 📈 СРАВНЕНИЕ С ПРЕДЫДУЩИМ ОБУЧЕНИЕМ

| Метрика | Старый датасет | Новый датасет (ожидаемо) |
|---------|----------------|--------------------------|
| **Примеров** | 388,666 | 104,300 |
| **Классов** | 72 | 55 |
| **Дисбаланс** | 12,673x | 2,810x ✅ |
| **Accuracy** | 78.1% | 80-88% ⬆️ |
| **F1 Macro** | 49.9% | 60-75% ⬆️ |
| **F1 Weighted** | 77.3% | 78-86% ⬆️ |

**Вывод:** Новый датасет должен дать **лучшее качество** на редких классах!

---

## 🎯 РЕКОМЕНДУЕМЫЙ ПЛАН

### День 0 (сейчас): Подготовка ✅
- [x] Данные подготовлены
- [x] Скрипты готовы
- [ ] Проверить окружение: `python scripts/check_environment.py`

### День 1-2: Обучение
```bash
# Рекомендую: NUM_EPOCHS = 5 в train_qlora.py
python scripts/train_qlora.py

# Мониторинг
tensorboard --logdir=logs/  # другой терминал
watch -n 1 nvidia-smi       # еще один терминал
```

### День 3: Оценка
```bash
# Быстрая оценка
python scripts/evaluate.py  # SAMPLE_SIZE = 1000

# Если хорошо (>80%) - полная оценка
# Измените SAMPLE_SIZE = 5000
python scripts/evaluate.py
```

### День 4: Использование
```bash
# Тестирование
python scripts/inference.py

# Развертывание API
python api_server.py
```

---

## 📚 ДОКУМЕНТАЦИЯ

**Полная информация:**
- **TRAINING_ANALYSIS_AND_PLAN.md** ← Подробный анализ и план (ВСЁ!)
- **README.md** - Основная документация проекта
- **CLASS_BALANCING.md** - Про работу с дисбалансом классов
- **MONITORING_GUIDE.md** - Как мониторить обучение
- **EVALUATION_GUIDE.txt** - Как оценивать модель

**Быстрые справки:**
- **QUICK_CHECK.txt** - Что делать если что-то не так
- **IMPROVEMENTS_SUMMARY.txt** - Улучшения в проекте

---

## 🚀 ГОТОВЫ? НАЧИНАЙТЕ!

```bash
# ШАГ 1: Проверка (30 секунд)
cd /home/zarina/Work/RPA/gemma_finetuning
conda activate rpa
python scripts/check_environment.py

# ШАГ 2: Обучение (1-2 дня)
python scripts/train_qlora.py

# ШАГ 3: Наблюдайте за процессом
# В другом терминале:
tensorboard --logdir=logs/
```

**Если всё хорошо - модель будет готова через 1-2 дня!**

**Ожидаемый результат:**
- ✅ F1 Macro: 60-75% (против 50% на старом)
- ✅ Accuracy: 80-88%
- ✅ Модель хорошо справляется и с редкими классами

---

**Удачи! 🎉**

*P.S. Если что-то непонятно - смотрите TRAINING_ANALYSIS_AND_PLAN.md*



