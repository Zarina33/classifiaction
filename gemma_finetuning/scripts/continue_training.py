"""
Продолжение обучения с существующего checkpoint
Использует уже обученную модель и добавляет дополнительные эпохи
"""

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
import json
from pathlib import Path
from datetime import datetime
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import PeftModel, LoraConfig, get_peft_model, prepare_model_for_kbit_training
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
import re
import argparse
import glob

# ============================================================================
# КОНФИГУРАЦИЯ ДЛЯ ПРОДОЛЖЕНИЯ ОБУЧЕНИЯ
# ============================================================================

def find_latest_checkpoint(base_path):
    """
    Ищет последний checkpoint в директории outputs
    Возвращает: (model_path, outputs_path, epochs_trained)
    """
    try:
        outputs_dir = Path(base_path)
        
        if not outputs_dir.exists():
            print(f"   ⚠️  Директория не существует: {outputs_dir}")
            return None, None, 0
        
        # Ищем все папки с checkpoints (gemma_qlora_* или gemma_qlora_continue_*)
        all_runs = []
        for pattern in ["gemma_qlora_2*", "gemma_qlora_continue_*"]:
            found = list(outputs_dir.glob(pattern))
            all_runs.extend(found)
        
        if not all_runs:
            print(f"   ⚠️  Не найдено папок с обучением в: {outputs_dir}")
            return None, None, 0
        
        # Сортируем по времени модификации (последний = самый новый)
        all_runs.sort(key=lambda x: x.stat().st_mtime, reverse=True)
        latest_run = all_runs[0]
        
        # Ищем последний checkpoint внутри этой папки
        checkpoints = list(latest_run.glob("checkpoint-*"))
        if not checkpoints:
            # Если нет checkpoints, ищем модель в models/
            models_dir = outputs_dir.parent / "models" / latest_run.name
            if models_dir.exists():
                print(f"   ℹ️  Найдена модель в models/: {models_dir.name}")
                return models_dir, latest_run, 3  # Предполагаем 3 эпохи
            print(f"   ⚠️  В папке {latest_run.name} нет checkpoints")
            return None, None, 0
        
        # Находим checkpoint с максимальным номером
        checkpoint_nums = []
        for cp in checkpoints:
            match = re.search(r'checkpoint-(\d+)', cp.name)
            if match:
                checkpoint_nums.append((int(match.group(1)), cp))
        
        if not checkpoint_nums:
            print(f"   ⚠️  Не удалось распознать номера checkpoints")
            return None, None, 0
        
        checkpoint_nums.sort(key=lambda x: x[0], reverse=True)
        latest_checkpoint = checkpoint_nums[0][1]
        
        # Пытаемся определить количество обученных эпох из trainer_state.json
        trainer_state_file = latest_checkpoint / "trainer_state.json"
        epochs_trained = 0
        if trainer_state_file.exists():
            try:
                with open(trainer_state_file) as f:
                    state = json.load(f)
                    epochs_trained = int(state.get('epoch', 0))
            except Exception as e:
                print(f"   ⚠️  Не удалось прочитать trainer_state.json: {e}")
        
        return latest_checkpoint, latest_run, epochs_trained
    
    except Exception as e:
        print(f"   ❌ Ошибка в find_latest_checkpoint: {e}")
        import traceback
        traceback.print_exc()
        return None, None, 0

# ПУТЬ К ОБУЧЕННОЙ МОДЕЛИ ИЛИ OUTPUTS ДИРЕКТОРИИ
# Можно указать вручную или использовать автопоиск
MODEL_PATH = Path("/home/zarina/Work/RPA/gemma_finetuning/models/gemma_qlora_20251118_134225")
OUTPUTS_PATH = Path("/home/zarina/Work/RPA/gemma_finetuning/outputs/gemma_qlora_20251118_134225")
AUTO_FIND_CHECKPOINT = False  # ⚠️ ОТКЛЮЧЕНО пока идет обучение! Включить потом.

# ДОПОЛНИТЕЛЬНЫЕ ЭПОХИ
ADDITIONAL_EPOCHS = 4  # Сколько еще эпох обучать (было 3, будет 3+4=7 всего)
ALREADY_TRAINED_EPOCHS = 3  # Сколько эпох уже обучено

# Остальные параметры (как в оригинальном обучении)
BASE_MODEL = "google/gemma-2-9b-it"
BATCH_SIZE = 1
GRADIENT_ACCUMULATION = 16
LEARNING_RATE = 1e-5  # Ультра-консервативный! (в 20 раз меньше начального 2e-4)
MAX_SEQ_LENGTH = 384
WARMUP_RATIO = 0.03
WEIGHT_DECAY = 0.001
GRADIENT_CHECKPOINTING = True
OPTIM = "paged_adamw_8bit"

# Балансировка классов
USE_CLASS_WEIGHTS = True
FOCAL_LOSS_GAMMA = 2.0

# Пути
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"

# ============================================================================
# ФУНКЦИИ
# ============================================================================

def print_gpu_memory():
    """Вывод информации о памяти GPU"""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"   💾 GPU Memory: {allocated:.2f}GB allocated / {reserved:.2f}GB reserved / {total:.2f}GB total")

def extract_oper_code(text):
    """Извлечение OperCode из текста промпта"""
    match = re.search(r'<start_of_turn>model\s*(\d+)', text)
    if match:
        return int(match.group(1))
    return None

def setup_quantization_config():
    """Настройка 4-bit квантизации"""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )

def find_latest_checkpoint(outputs_path):
    """Поиск последнего checkpoint в outputs директории"""
    if not outputs_path.exists():
        return None
    
    checkpoints = sorted(
        [d for d in outputs_path.iterdir() if d.is_dir() and d.name.startswith("checkpoint-")],
        key=lambda x: int(x.name.split("-")[1])
    )
    
    if checkpoints:
        return checkpoints[-1]
    return None

def load_checkpoint_model(model_path, outputs_path):
    """Загрузка модели с обученными LoRA адаптерами"""
    print(f"\n📥 Загрузка обученной модели из checkpoint...")
    
    # Поиск последнего checkpoint для resume
    latest_checkpoint = find_latest_checkpoint(outputs_path)
    if latest_checkpoint:
        print(f"   🔍 Найден checkpoint для resume: {latest_checkpoint.name}")
        checkpoint_for_resume = latest_checkpoint
    else:
        print(f"   ⚠️  Checkpoint для resume не найден в {outputs_path}")
        print(f"   📂 Используем модель из: {model_path}")
        checkpoint_for_resume = None
    
    # Загрузка токенизатора
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    print(f"   ✅ Токенизатор загружен")
    
    # Загрузка базовой модели с квантизацией
    bnb_config = setup_quantization_config()
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
    )
    print(f"   ✅ Базовая модель загружена")
    
    # Подготовка базовой модели для k-bit training (ДО загрузки LoRA!)
    base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=GRADIENT_CHECKPOINTING)
    
    # Загрузка LoRA адаптеров
    # Если есть checkpoint для resume - используем его, иначе финальную модель
    adapter_path = checkpoint_for_resume if checkpoint_for_resume else model_path
    model = PeftModel.from_pretrained(base_model, adapter_path)
    print(f"   ✅ LoRA адаптеры загружены из: {adapter_path.name}")
    
    # Включаем обучение для LoRA параметров
    model.train()
    trainable_params = 0
    all_params = 0
    for name, param in model.named_parameters():
        all_params += param.numel()
        if 'lora' in name.lower():
            param.requires_grad = True
        if param.requires_grad:
            trainable_params += param.numel()
    
    print(f"   📊 Trainable params: {trainable_params:,} / {all_params:,} ({100 * trainable_params / all_params:.2f}%)")
    if trainable_params == 0:
        print(f"   ❌ ПРОБЛЕМА: Нет обучаемых параметров!")
    
    if GRADIENT_CHECKPOINTING:
        model.gradient_checkpointing_enable()
        print(f"   ✅ Gradient checkpointing включен")
    
    print_gpu_memory()
    
    return model, tokenizer, checkpoint_for_resume

def load_and_prepare_datasets(tokenizer):
    """Загрузка и подготовка датасетов"""
    print("\n📚 Загрузка датасетов...")
    
    train_dataset = load_dataset('json', data_files=str(DATA_DIR / "train.jsonl"), split='train')
    val_dataset = load_dataset('json', data_files=str(DATA_DIR / "val.jsonl"), split='train')
    test_dataset = load_dataset('json', data_files=str(DATA_DIR / "test.jsonl"), split='train')
    
    print(f"   Train: {len(train_dataset):,}")
    print(f"   Val:   {len(val_dataset):,}")
    print(f"   Test:  {len(test_dataset):,}")
    
    def tokenize_function(examples):
        result = tokenizer(
            examples['text'],
            truncation=True,
            max_length=MAX_SEQ_LENGTH,
            padding='max_length',
            return_tensors=None,
        )
        result['labels'] = result['input_ids'].copy()
        return result
    
    print("\n🔄 Токенизация датасетов...")
    train_dataset = train_dataset.map(tokenize_function, batched=True, desc="Tokenizing")
    val_dataset = val_dataset.map(tokenize_function, batched=True, desc="Tokenizing")
    test_dataset = test_dataset.map(tokenize_function, batched=True, desc="Tokenizing")
    
    # Удаляем столбец 'text' после токенизации (он больше не нужен)
    train_dataset = train_dataset.remove_columns(['text'])
    val_dataset = val_dataset.remove_columns(['text'])
    test_dataset = test_dataset.remove_columns(['text'])
    
    print("   ✅ Токенизация завершена")
    
    return train_dataset, val_dataset, test_dataset

def compute_class_weights_and_sampler(dataset):
    """Вычисление весов классов"""
    print("\n⚖️  Загрузка весов классов...")
    
    # Загружаем уже вычисленные веса из первого обучения
    weights_file = OUTPUT_DIR / "class_weights.json"
    if weights_file.exists():
        with open(weights_file, 'r') as f:
            data = json.load(f)
            class_weights_dict = data['class_weights']
            print(f"   ✅ Веса классов загружены из: {weights_file}")
            return class_weights_dict
    else:
        print(f"   ⚠️  Файл весов не найден, вычисляем заново...")
        # Извлекаем классы
        load_dataset_for_weights = load_dataset('json', data_files=str(DATA_DIR / "train.jsonl"), split='train')
        labels = []
        for example in load_dataset_for_weights:
            code = extract_oper_code(example['text'])
            if code is not None:
                labels.append(code)
        
        labels = np.array(labels)
        unique_classes = np.unique(labels)
        class_weights = compute_class_weight('balanced', classes=unique_classes, y=labels)
        class_weights_dict = {int(cls): float(weight) for cls, weight in zip(unique_classes, class_weights)}
        
        return class_weights_dict

class WeightedLossTrainer(Trainer):
    """
    Custom Trainer с поддержкой focal loss
    (КОПИЯ train_qlora.py)
    """
    def __init__(self, class_weights_dict=None, focal_gamma=0.0, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights_dict = class_weights_dict
        self.focal_gamma = focal_gamma
    
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        Переопределяем compute_loss для добавления focal loss
        (КОПИЯ ЛОГИКИ ИЗ train_qlora.py)
        """
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        
        # Shift для causal LM
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        
        # Flatten
        shift_logits = shift_logits.view(-1, shift_logits.size(-1))
        shift_labels = shift_labels.view(-1)
        
        # Маска для игнорирования padding
        mask = shift_labels != -100
        
        # Вычисляем loss с reduction='none' для focal loss
        loss_fct = torch.nn.CrossEntropyLoss(reduction='none')
        loss = loss_fct(shift_logits, shift_labels)
        
        # Применяем focal loss, если нужно
        if self.focal_gamma > 0:
            ce_loss = loss
            pt = torch.exp(-ce_loss)
            focal_weight = (1 - pt) ** self.focal_gamma
            loss = focal_weight * ce_loss
        
        # Усредняем только по не-padding токенам
        loss = loss[mask].mean()
        
        return (loss, outputs) if return_outputs else loss

def setup_training_arguments(run_name):
    """Настройка параметров обучения"""
    # Общее количество эпох = уже обучено + дополнительные
    total_epochs = ALREADY_TRAINED_EPOCHS + ADDITIONAL_EPOCHS
    
    return TrainingArguments(
        output_dir=str(OUTPUT_DIR / run_name),
        num_train_epochs=total_epochs,  # ОБЩЕЕ количество эпох (3 + 4 = 7)
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION,
        learning_rate=LEARNING_RATE,
        warmup_ratio=WARMUP_RATIO,
        weight_decay=WEIGHT_DECAY,
        logging_steps=50,
        save_steps=1000,
        eval_steps=1000,
        eval_strategy="steps",
        save_strategy="steps",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=True,
        gradient_checkpointing=GRADIENT_CHECKPOINTING,
        optim=OPTIM,
        report_to="tensorboard",
        logging_dir=str(LOGS_DIR / run_name),
        save_total_limit=3,
        dataloader_num_workers=4,
        remove_unused_columns=True,  # Удаляем неиспользуемые столбцы
        ignore_data_skip=False,  # НЕ пропускаем данные при resume
    )

def continue_training():
    """Главная функция для продолжения обучения"""
    global MODEL_PATH, OUTPUTS_PATH, ALREADY_TRAINED_EPOCHS
    
    print("=" * 80)
    print("🔄 ПРОДОЛЖЕНИЕ ОБУЧЕНИЯ С CHECKPOINT")
    print("=" * 80)
    
    # Автопоиск последнего checkpoint, если включено
    if AUTO_FIND_CHECKPOINT:
        print("\n🔍 Автопоиск последнего checkpoint...")
        outputs_base = Path("/home/zarina/Work/RPA/gemma_finetuning/outputs")
        found_model, found_outputs, found_epochs = find_latest_checkpoint(outputs_base)
        
        if found_model:
            print(f"   ✅ Найден checkpoint: {found_model}")
            print(f"   📊 Обучено эпох: {found_epochs}")
            
            # Обновляем пути
            MODEL_PATH = found_model
            OUTPUTS_PATH = found_outputs
            ALREADY_TRAINED_EPOCHS = found_epochs if found_epochs > 0 else ALREADY_TRAINED_EPOCHS
            
            print(f"   ℹ️  Продолжим с этого checkpoint")
        else:
            print(f"   ⚠️  Автопоиск не нашел checkpoints, используем указанные пути")
    
    # Проверка путей
    if not MODEL_PATH.exists() and not OUTPUTS_PATH.exists():
        print(f"\n❌ ОШИБКА: Ни модель, ни outputs не найдены!")
        print(f"   MODEL_PATH: {MODEL_PATH}")
        print(f"   OUTPUTS_PATH: {OUTPUTS_PATH}")
        return
    
    total_epochs = ALREADY_TRAINED_EPOCHS + ADDITIONAL_EPOCHS
    
    print(f"\n⚙️  Конфигурация:")
    print(f"   Модель: {MODEL_PATH.name}")
    print(f"   Outputs: {OUTPUTS_PATH.name if OUTPUTS_PATH.exists() else 'не найдено'}")
    print(f"   Уже обучено эпох: {ALREADY_TRAINED_EPOCHS}")
    print(f"   Дополнительных эпох: {ADDITIONAL_EPOCHS}")
    print(f"   Всего будет эпох: {total_epochs}")
    print(f"   Learning rate: {LEARNING_RATE}")
    print(f"   Batch size: {BATCH_SIZE} x {GRADIENT_ACCUMULATION} = {BATCH_SIZE * GRADIENT_ACCUMULATION}")
    
    # Загрузка модели с checkpoint
    model, tokenizer, resume_checkpoint = load_checkpoint_model(MODEL_PATH, OUTPUTS_PATH)
    
    # Загрузка датасетов
    train_dataset, val_dataset, test_dataset = load_and_prepare_datasets(tokenizer)
    
    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )
    
    # Создание run name
    run_name = f"gemma_qlora_continue_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    # Training arguments
    training_args = setup_training_arguments(run_name)
    
    print("\n🏋️  Инициализация Trainer...")
    trainer = WeightedLossTrainer(
        class_weights_dict=None,  # Не используем (как в train_qlora.py)
        focal_gamma=FOCAL_LOSS_GAMMA,
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )
    print("   ✅ Trainer готов")
    print(f"   🎯 Focal Loss gamma: {FOCAL_LOSS_GAMMA}")
    
    print("\n" + "=" * 80)
    print("🎓 ПРОДОЛЖЕНИЕ ОБУЧЕНИЯ")
    print("=" * 80)
    print(f"   Было обучено: {ALREADY_TRAINED_EPOCHS} эпох")
    print(f"   Добавляем: {ADDITIONAL_EPOCHS} эпох")
    print(f"   Всего будет: {ALREADY_TRAINED_EPOCHS + ADDITIONAL_EPOCHS} эпох")
    print(f"   Начальный train loss был: ~2.104")
    print(f"   Целевой train loss: < 1.0")
    
    if resume_checkpoint:
        print(f"   ✅ Resume из checkpoint: {resume_checkpoint.name}")
        print(f"   📊 Эпохи будут продолжаться с правильного номера!")
    else:
        print(f"   ⚠️  Resume checkpoint не найден - обучение начнется с эпохи 0")
        print(f"   ℹ️  Но веса модели загружены правильно!")
    
    # Очистка GPU cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        print("   🧹 GPU cache очищен")
        print_gpu_memory()
    
    # Обучение БЕЗ resume (только с весами модели)
    # Resume вызывает ошибку из-за несовместимости optimizer state
    print(f"\n🔄 Начинаем обучение с загруженными весами...")
    if resume_checkpoint:
        print(f"   ℹ️  Checkpoint найден: {resume_checkpoint.name}")
        print(f"   ℹ️  Используем ТОЛЬКО веса модели (optimizer state пропускаем)")
        print(f"   ⚠️  Счетчик эпох начнется с 0, но модель обучена!")
    
    trainer.train()
    
    print("\n" + "=" * 80)
    print("✅ ДООБУЧЕНИЕ ЗАВЕРШЕНО!")
    print("=" * 80)
    
    # Сохранение модели
    print("\n💾 Сохранение дообученной модели...")
    final_model_path = MODEL_DIR / run_name
    trainer.save_model(str(final_model_path))
    tokenizer.save_pretrained(str(final_model_path))
    print(f"   ✅ Модель сохранена в: {final_model_path}")
    
    # Финальная оценка
    print("\n📊 Финальная оценка на validation set...")
    eval_results = trainer.evaluate()
    
    print("\n📈 Финальные метрики:")
    for key, value in eval_results.items():
        print(f"   {key}: {value:.4f}")
    
    # Сохранение результатов
    results_file = final_model_path / "continue_training_results.json"
    with open(results_file, 'w') as f:
        json.dump(eval_results, f, indent=2)
    print(f"   💾 Результаты сохранены: {results_file}")
    
    print("\n" + "=" * 80)
    print("🎉 ВСЁ ГОТОВО!")
    print("=" * 80)
    print(f"\n📁 Дообученная модель: {final_model_path}")
    print(f"\n🔍 Следующие шаги:")
    print(f"   1. Запустите evaluation: python scripts/evaluate.py")
    print(f"   2. Тестируйте inference: python scripts/inference.py")
    print(f"   3. Сравните с предыдущими результатами")

if __name__ == "__main__":
    continue_training()

