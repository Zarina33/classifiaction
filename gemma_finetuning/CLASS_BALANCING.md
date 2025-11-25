# Балансировка Классов для Fine-tuning

## 🎯 Проблема

В датасете сильный дисбаланс классов:
- **Топ класс (10151)**: 101,385 примеров (26%)
- **Редкие классы**: всего 8-20 примеров
- **Соотношение**: 26% vs 0.01% (~2600x разница!)

Без балансировки модель будет:
- ✅ Хорошо предсказывать частые классы (80101, 10151, 21601)
- ❌ Игнорировать редкие классы
- ❌ Высокая общая accuracy, но плохая per-class performance

## ✅ Реализованные решения

### 1. **Focal Loss** 
```python
FOCAL_LOSS_GAMMA = 2.0  # Фокус на сложных примерах
```

**Как работает:**
- Снижает вес для легко классифицируемых примеров
- Увеличивает вес для сложных/ошибочных примеров
- Gamma=2.0 - стандартное значение из оригинальной статьи

**Когда использовать:**
- ✅ Сильный дисбаланс (>100x)
- ✅ Много классов (>50)
- ❌ Выключить (gamma=0) для balanced данных

### 2. **Class Weights**
```python
USE_CLASS_WEIGHTS = True
```

**Как работает:**
- Вычисляет веса: `w_i = n_samples / (n_classes * n_samples_i)`
- Редким классам присваивается больший вес в loss
- Модель "штрафуется" сильнее за ошибки на редких классах

**Веса автоматически вычисляются и сохраняются в:**
```
outputs/class_weights.json
```

### 3. **Weighted Random Sampler** (подготовлен, но не активен)
```python
USE_WEIGHTED_SAMPLER = True  # Пока не используется в trainer
```

**Примечание:** Требует дополнительной кастомизации DataLoader.
В текущей версии веса классов применяются через loss function.

### 4. **Улучшенные метрики**

#### Основные метрики:
- **Accuracy**: Общая точность (может быть обманчива при дисбалансе)
- **F1 Macro**: Среднее F1 по всем классам (показывает реальное качество)
- **F1 Micro**: F1 с учетом всех примеров (близко к accuracy)

#### Выбор лучшей модели:
```python
metric_for_best_model="eval_f1_macro"  # Вместо eval_loss
greater_is_better=True
```

**Почему F1 Macro?**
- ✅ Учитывает качество по всем классам равномерно
- ✅ Не дает модели "схитрить" за счет частых классов
- ✅ Лучше отражает реальную пользу модели

## 📊 Мониторинг

### В процессе обучения:
```bash
tensorboard --logdir gemma_finetuning/logs
```

**Смотреть на:**
- `eval_f1_macro` - должен расти
- `eval_f1_micro` vs `eval_f1_macro` - разница показывает дисбаланс
- `train_loss` vs `eval_loss` - проверка на overfitting

### После обучения:
```bash
python scripts/evaluate.py
```

Покажет:
- Per-class precision/recall/F1
- Confusion matrix
- Проблемные классы

## ⚙️ Настройка параметров

### Если модель переобучается на редких классах:
```python
FOCAL_LOSS_GAMMA = 1.5  # Уменьшить focal loss
USE_CLASS_WEIGHTS = False  # Выключить веса
```

### Если модель игнорирует редкие классы:
```python
FOCAL_LOSS_GAMMA = 3.0  # Увеличить focal loss
MIN_SAMPLES_PER_CLASS = 50  # Поднять порог в prepare_data.py
```

### Если не хватает памяти:
```python
BATCH_SIZE = 1  # Уменьшить batch
GRADIENT_ACCUMULATION = 16  # Увеличить accumulation
MAX_SEQ_LENGTH = 256  # Уменьшить длину последовательности
```

## 🎓 Ожидаемые результаты

### Хорошо:
- **F1 Macro**: 0.60-0.80
- **F1 Micro**: 0.75-0.90
- **Accuracy**: 0.75-0.90

### Плохо (модель не обучилась):
- **F1 Macro** < 0.50
- **F1 Macro** << **F1 Micro** (большая разница)
- Точность на редких классах < 0.10

## 📝 Файлы с результатами

После обучения сохраняются:
```
outputs/class_weights.json          # Веса классов
models/<run_name>/
  ├── adapter_config.json           # LoRA конфигурация
  ├── adapter_model.bin             # Обученные веса
  ├── training_config.json          # Параметры обучения
  └── evaluation_results.json       # Финальные метрики
logs/<run_name>/
  └── events.out.tfevents.*         # TensorBoard логи
```

## 🔬 Дополнительные техники (для будущего)

### 1. Data Augmentation
- Перефразирование PaymentComment
- Синонимы и вариации

### 2. Oversampling редких классов
- SMOTE (для текстов сложно)
- Простое дублирование

### 3. Two-stage training
- Сначала на частых классах
- Потом fine-tune на редких

### 4. Hierarchical classification
- Группировка похожих кодов
- Сначала предсказать группу, потом точный код

## 🚀 Быстрый старт

```bash
# 1. Подготовка данных (уже сделано)
python scripts/prepare_data.py

# 2. Обучение с балансировкой
python scripts/train_qlora.py

# 3. Оценка результатов
python scripts/evaluate.py

# 4. Мониторинг (в отдельном терминале)
tensorboard --logdir logs
```

## 📚 Литература

- [Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002)
- [Class Imbalance in Machine Learning](https://developers.google.com/machine-learning/data-prep/construct/sampling-splitting/imbalanced-data)
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)




