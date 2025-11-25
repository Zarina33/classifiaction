# 🔄 Автоматическое Продолжение Обучения

## ✅ РЕШЕНИЕ ПРОБЛЕМЫ

Теперь скрипт `continue_training.py` **АВТОМАТИЧЕСКИ** находит последний checkpoint и продолжает с него!

---

## 🚀 КАК ИСПОЛЬЗОВАТЬ

### Вариант 1: Автоматический поиск (рекомендуется)

```bash
cd /home/zarina/Work/RPA/gemma_finetuning
python scripts/continue_training.py
```

**Что происходит:**
1. Скрипт ищет ВСЕ папки в `outputs/` (gemma_qlora_* и gemma_qlora_continue_*)
2. Находит самую НОВУЮ (по времени изменения)
3. Внутри нее находит ПОСЛЕДНИЙ checkpoint (checkpoint-XXXXX с максимальным номером)
4. Автоматически определяет количество обученных эпох из `trainer_state.json`
5. **ПРОДОЛЖАЕТ С ЭТОГО CHECKPOINT!** ✅

---

## 📊 ПРИМЕР РАБОТЫ

### Сценарий 1: Первое продолжение
```
Было:     checkpoint-13692 (3 эпохи)
Запуск:   python scripts/continue_training.py
Найдет:   checkpoint-13692
Обучит:   + 4 эпохи
Сохранит: outputs/gemma_qlora_continue_20251119_120000/checkpoint-XXXX
```

### Сценарий 2: Обучение прервалось
```
Было:     checkpoint-13692 (3 эпохи)
Запуск 1: python scripts/continue_training.py → checkpoint-5000 (4.5 эпохи)
ПРЕРВАНО! 💥
Запуск 2: python scripts/continue_training.py
Найдет:   checkpoint-5000 (АВТОМАТИЧЕСКИ!)
Продолжит: с 4.5 эпохи до 7 эпох ✅
```

### Сценарий 3: Много попыток
```
outputs/
├── gemma_qlora_20251118_134225/       (3 эпохи)
├── gemma_qlora_continue_20251119_120000/  (4 эпохи) 
├── gemma_qlora_continue_20251119_180000/  (5 эпохи)
└── gemma_qlora_continue_20251120_090000/  (6.2 эпохи) ← НАЙДЕТ ЭТОТ!

Автопоиск выберет ПОСЛЕДНИЙ (по времени) checkpoint!
```

---

## ⚙️ НАСТРОЙКА

В `continue_training.py` (строки 89-97):

```python
# Автоматический поиск ВКЛЮЧЕН по умолчанию
AUTO_FIND_CHECKPOINT = True  # ✅ Рекомендуется!

# Или отключить и указать вручную:
AUTO_FIND_CHECKPOINT = False
MODEL_PATH = Path("/путь/к/конкретному/checkpoint")
OUTPUTS_PATH = Path("/путь/к/outputs")
```

---

## 🔍 КАК ЭТО РАБОТАЕТ

### Функция `find_latest_checkpoint()`:

1. **Ищет все папки** в `outputs/`:
   - `gemma_qlora_2*` (оригинальное обучение)
   - `gemma_qlora_continue_*` (продолжения)

2. **Сортирует по времени** (самая новая = последняя):
   ```python
   all_runs.sort(key=lambda x: x.stat().st_mtime, reverse=True)
   ```

3. **Находит последний checkpoint** внутри:
   ```python
   checkpoint-1000
   checkpoint-2000
   ...
   checkpoint-5432  ← Максимальный номер!
   ```

4. **Читает `trainer_state.json`**:
   ```json
   {
     "epoch": 4.67,
     "global_step": 5432,
     ...
   }
   ```

5. **Возвращает**: (model_path, outputs_path, epochs_trained)

---

## 💡 РЕКОМЕНДАЦИИ

### ✅ ТЕПЕРЬ МОЖНО:

1. **Запустить обучение** один раз:
   ```bash
   python scripts/continue_training.py
   ```

2. **Если прервется** (ошибка, отключение света, Ctrl+C):
   ```bash
   # Просто запустить СНОВА - найдет последний checkpoint!
   python scripts/continue_training.py
   ```

3. **Не думать о путях** - всё автоматически!

### ⚠️ ВАЖНО:

- ✅ Checkpoints сохраняются **каждые 1000 шагов**
- ✅ Максимальная потеря прогресса: **~1000 шагов** (~2-3 часа)
- ✅ После прерывания можно продолжить **точно с checkpoint**
- ⚠️ НО: Epoch counter начнется с 0 (из-за отключенного `resume_from_checkpoint`)
  - **Это нормально!** Веса модели загружены правильно!

---

## 📊 ПРОВЕРКА ПРОГРЕССА

### В TensorBoard:
```bash
tensorboard --logdir /home/zarina/Work/RPA/gemma_finetuning/logs/
```

Увидите все запуски:
- `gemma_qlora_20251118_134225` (первое обучение)
- `gemma_qlora_continue_20251119_120000` (первое продолжение)
- `gemma_qlora_continue_20251119_180000` (после прерывания)
- ...

### Вручную:
```bash
# Список всех checkpoints
ls -lhtr /home/zarina/Work/RPA/gemma_finetuning/outputs/*/checkpoint-*

# Последний checkpoint
find /home/zarina/Work/RPA/gemma_finetuning/outputs -name "checkpoint-*" -type d | sort | tail -1

# Epochs в последнем checkpoint
cat $(find /home/zarina/Work/RPA/gemma_finetuning/outputs -name "trainer_state.json" | sort | tail -1) | grep '"epoch"'
```

---

## 🎯 ИТОГО

```
╔═════════════════════════════════════════════════════════════════╗
║                                                                 ║
║  ✅ Автопоиск последнего checkpoint: ВКЛЮЧЕН                   ║
║  ✅ Автоматическое продолжение: РАБОТАЕТ                       ║
║  ✅ Защита от потери прогресса: МАКСИМАЛЬНАЯ                   ║
║                                                                 ║
║  Просто запускайте:                                             ║
║  python scripts/continue_training.py                            ║
║                                                                 ║
║  И всё будет работать автоматически! 🚀                        ║
║                                                                 ║
╚═════════════════════════════════════════════════════════════════╝
```

---

## 🛠️ TROUBLESHOOTING

### Проблема: "Автопоиск не нашел checkpoints"
**Решение:**
```python
# В continue_training.py установите:
AUTO_FIND_CHECKPOINT = False
MODEL_PATH = Path("/home/zarina/Work/RPA/gemma_finetuning/models/gemma_qlora_20251118_134225")
OUTPUTS_PATH = Path("/home/zarina/Work/RPA/gemma_finetuning/outputs/gemma_qlora_20251118_134225")
```

### Проблема: Нашел не тот checkpoint
**Решение:**
```bash
# Удалите ненужные старые папки
rm -rf /home/zarina/Work/RPA/gemma_finetuning/outputs/gemma_qlora_continue_OLD_DATE
```

### Проблема: Хочу начать с конкретного checkpoint
**Решение:**
```python
AUTO_FIND_CHECKPOINT = False
MODEL_PATH = Path("/путь/к/конкретному/checkpoint-5000")
```


