"""
Подготовка данных из merged_transfers.txt для обучения модели
Адаптированная версия для нового датасета
"""

import pandas as pd
import json
from pathlib import Path
from sklearn.model_selection import train_test_split
import numpy as np

# ============================================================================
# КОНФИГУРАЦИЯ
# ============================================================================

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
INPUT_FILE = BASE_DIR.parent / "merged_transfers.txt"  # Файл в корне RPA

# Параметры
MIN_SAMPLES_PER_CLASS = 10  # Минимум примеров для класса
RANDOM_SEED = 42
TRAIN_SIZE = 0.70
VAL_SIZE = 0.15
TEST_SIZE = 0.15

# ============================================================================
# ФУНКЦИИ
# ============================================================================

def load_dataset(file_path):
    """Загрузка датасета из TSV файла"""
    print(f"📂 Загрузка данных из {file_path}...")
    df = pd.read_csv(file_path, sep='\t')
    print(f"   ✅ Загружено {len(df):,} записей")
    return df

def analyze_class_distribution(df, column='OperCode'):
    """Анализ распределения классов"""
    print(f"\n📊 Анализ распределения {column}:")
    counts = df[column].value_counts()
    print(f"   • Уникальных классов: {len(counts)}")
    print(f"   • Самый частый: {counts.index[0]} ({counts.iloc[0]:,} примеров)")
    print(f"   • Самый редкий: {counts.index[-1]} ({counts.iloc[-1]:,} примеров)")
    print(f"   • Дисбаланс: {counts.iloc[0] / counts.iloc[-1]:.1f}x")
    return counts

def clean_data(df):
    """Очистка данных"""
    print("\n🧹 Очистка данных...")
    initial_count = len(df)
    
    # Удаляем записи с пустыми PaymentComment
    df = df.dropna(subset=['PaymentComment'])
    print(f"   • Удалено записей с пустым PaymentComment: {initial_count - len(df)}")
    
    # Удаляем дубликаты
    df = df.drop_duplicates(subset=['PaymentComment', 'OperCode'])
    duplicates_removed = initial_count - len(df)
    if duplicates_removed > 0:
        print(f"   • Удалено дубликатов: {duplicates_removed}")
    
    # Очищаем PaymentComment от лишних символов
    df['PaymentComment'] = df['PaymentComment'].str.strip()
    df['PaymentComment'] = df['PaymentComment'].str.replace('\t', ' ')
    df['PaymentComment'] = df['PaymentComment'].str.replace('\n', ' ')
    df['PaymentComment'] = df['PaymentComment'].str.replace('  +', ' ', regex=True)
    
    print(f"   ✅ Осталось записей: {len(df):,}")
    return df

def filter_rare_classes(df, min_samples=MIN_SAMPLES_PER_CLASS):
    """Фильтрация редких классов"""
    print(f"\n🔍 Фильтрация классов с < {min_samples} примеров...")
    initial_classes = df['OperCode'].nunique()
    initial_count = len(df)
    
    # Подсчет примеров по классам
    class_counts = df['OperCode'].value_counts()
    rare_classes = class_counts[class_counts < min_samples].index.tolist()
    
    if rare_classes:
        print(f"   • Редких классов: {len(rare_classes)}")
        print(f"   • Редкие классы: {rare_classes}")
        df = df[~df['OperCode'].isin(rare_classes)]
        print(f"   • Удалено примеров: {initial_count - len(df):,}")
    
    final_classes = df['OperCode'].nunique()
    print(f"   ✅ Классов после фильтрации: {final_classes} (было {initial_classes})")
    print(f"   ✅ Примеров после фильтрации: {len(df):,}")
    
    return df

def create_prompt(payment_comment, oper_code=None, for_training=True):
    """
    Создание промпта в формате Gemma
    
    Args:
        payment_comment: Текст платежа
        oper_code: Код операции (для обучения)
        for_training: True для обучения, False для inference
    """
    if for_training:
        # Формат для обучения (с ответом)
        prompt = f"""<start_of_turn>user
Определи код операции (OperCode) для следующего банковского платежа:

Платёж: {payment_comment}

Ответь только числовым кодом операции.<end_of_turn>
<start_of_turn>model
{oper_code}<end_of_turn>"""
    else:
        # Формат для inference (без ответа)
        prompt = f"""<start_of_turn>user
Определи код операции (OperCode) для следующего банковского платежа:

Платёж: {payment_comment}

Ответь только числовым кодом операции.<end_of_turn>
<start_of_turn>model
"""
    
    return prompt

def prepare_for_training(df):
    """Подготовка данных для обучения"""
    print("\n📝 Создание промптов...")
    
    # Создаем промпты
    df['text'] = df.apply(
        lambda row: create_prompt(row['PaymentComment'], row['OperCode']),
        axis=1
    )
    
    # Оставляем только нужные столбцы
    df_prepared = df[['text', 'OperCode', 'PaymentComment', 'Name']].copy()
    
    print(f"   ✅ Создано {len(df_prepared):,} промптов")
    return df_prepared

def split_dataset(df):
    """Разделение датасета на train/val/test с сохранением баланса классов"""
    print(f"\n✂️  Разделение датасета ({TRAIN_SIZE:.0%}/{VAL_SIZE:.0%}/{TEST_SIZE:.0%})...")
    
    # Stratified split для сохранения баланса классов
    train_df, temp_df = train_test_split(
        df,
        train_size=TRAIN_SIZE,
        random_state=RANDOM_SEED,
        stratify=df['OperCode']
    )
    
    # Разделяем оставшееся на val и test
    val_ratio = VAL_SIZE / (VAL_SIZE + TEST_SIZE)
    val_df, test_df = train_test_split(
        temp_df,
        train_size=val_ratio,
        random_state=RANDOM_SEED,
        stratify=temp_df['OperCode']
    )
    
    print(f"   • Train: {len(train_df):,} примеров")
    print(f"   • Val:   {len(val_df):,} примеров")
    print(f"   • Test:  {len(test_df):,} примеров")
    
    # Проверка баланса
    print("\n   Проверка баланса классов:")
    for split_name, split_df in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
        class_dist = split_df['OperCode'].value_counts(normalize=True).head(3)
        print(f"   • {split_name}: топ-3 классы - {dict(class_dist)}")
    
    return train_df, val_df, test_df

def save_datasets(train, val, test, output_dir):
    """Сохранение датасетов"""
    print(f"\n💾 Сохранение датасетов в {output_dir}...")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Сохраняем CSV
    train.to_csv(output_dir / "train.csv", index=False)
    val.to_csv(output_dir / "val.csv", index=False)
    test.to_csv(output_dir / "test.csv", index=False)
    print("   ✅ CSV файлы сохранены")
    
    # Сохраняем JSONL (формат для transformers)
    def save_jsonl(df, path):
        with open(path, 'w', encoding='utf-8') as f:
            for _, row in df.iterrows():
                json.dump({'text': row['text']}, f, ensure_ascii=False)
                f.write('\n')
    
    save_jsonl(train, output_dir / "train.jsonl")
    save_jsonl(val, output_dir / "val.jsonl")
    save_jsonl(test, output_dir / "test.jsonl")
    print("   ✅ JSONL файлы сохранены")
    
    # Сохраняем метаданные
    metadata = {
        "source_file": str(INPUT_FILE),
        "total_samples": len(train) + len(val) + len(test),
        "train_samples": len(train),
        "val_samples": len(val),
        "test_samples": len(test),
        "num_classes": train['OperCode'].nunique(),
        "class_distribution": train['OperCode'].value_counts().to_dict(),
        "min_samples_per_class": MIN_SAMPLES_PER_CLASS,
        "random_seed": RANDOM_SEED
    }
    
    with open(output_dir / "metadata.json", 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print("   ✅ metadata.json сохранен")

def main():
    print("=" * 80)
    print("🚀 ПОДГОТОВКА ДАННЫХ ИЗ merged_transfers.txt")
    print("=" * 80)
    
    # Проверка входного файла
    if not INPUT_FILE.exists():
        print(f"\n❌ ОШИБКА: Файл {INPUT_FILE} не найден!")
        print(f"   Убедитесь, что merged_transfers.txt находится в {INPUT_FILE.parent}")
        return
    
    # 1. Загрузка данных
    df = load_dataset(INPUT_FILE)
    
    # 2. Анализ распределения
    analyze_class_distribution(df)
    
    # 3. Очистка данных
    df = clean_data(df)
    
    # 4. Фильтрация редких классов
    df = filter_rare_classes(df)
    
    # 5. Подготовка промптов
    df = prepare_for_training(df)
    
    # 6. Разделение на train/val/test
    train_df, val_df, test_df = split_dataset(df)
    
    # 7. Сохранение
    save_datasets(train_df, val_df, test_df, DATA_DIR)
    
    print("\n" + "=" * 80)
    print("✅ ПОДГОТОВКА ЗАВЕРШЕНА!")
    print("=" * 80)
    print(f"\n📁 Результаты сохранены в: {DATA_DIR}")
    print("\n📊 Статистика:")
    print(f"   • Всего примеров: {len(train_df) + len(val_df) + len(test_df):,}")
    print(f"   • Train: {len(train_df):,}")
    print(f"   • Val: {len(val_df):,}")
    print(f"   • Test: {len(test_df):,}")
    print(f"   • Классов: {train_df['OperCode'].nunique()}")
    
    print("\n🎯 Следующий шаг:")
    print("   cd /home/zarina/Work/RPA/gemma_finetuning")
    print("   python scripts/train_qlora.py")
    print("\n" + "=" * 80)

if __name__ == "__main__":
    main()



