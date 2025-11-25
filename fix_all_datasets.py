#!/usr/bin/env python3
"""
Применяем исправления ко всем датасетам
"""

import pandas as pd

# Загружаем справочник кодов
credit_codes = {}
with open('/home/zarina/Work/RPA/dataset/credit_codes.txt', 'r', encoding='utf-8') as f:
    lines = f.readlines()
    for line in lines[1:]:
        line = line.strip()
        if line:
            parts = line.split('\t')
            if len(parts) >= 2:
                code = parts[0].strip()
                name = parts[1].strip()
                credit_codes[code] = name

# Коды для замены
codes_to_fix = {
    41302: 41301,
    42002: 42001,
    70300: 70301,
    80102: 80101,
    80202: 80201,
    80302: 80301,
    80502: 80501,
    90402: 90401
}

# Список датасетов для обработки
datasets = [
    '/home/zarina/Work/RPA/data/dataset_with_purposes_corrected.csv',
    '/home/zarina/Work/RPA/data/dataset_with_purposes.csv',
]

for dataset_path in datasets:
    try:
        print(f"\n{'='*100}")
        print(f"Обработка: {dataset_path}")
        print('='*100)
        
        df = pd.read_csv(dataset_path)
        print(f"Исходный размер: {len(df)} строк")
        
        # Замена кодов
        for old_code, new_code in codes_to_fix.items():
            count = len(df[df['OperCode'] == old_code])
            if count > 0:
                new_purpose = credit_codes.get(str(new_code), 'NOT FOUND')
                df.loc[df['OperCode'] == old_code, 'OperCode'] = new_code
                df.loc[df['OperCode'] == new_code, 'PurposeName'] = new_purpose
                print(f"  ✓ {old_code} → {new_code}: {count} строк")
        
        # Удаление строк с 100201
        count_100201 = len(df[df['OperCode'] == 100201])
        if count_100201 > 0:
            df = df[df['OperCode'] != 100201]
            print(f"  ✓ Удалено OperCode 100201: {count_100201} строк")
        
        print(f"Финальный размер: {len(df)} строк")
        
        # Сохраняем
        output_path = dataset_path.replace('.csv', '_final.csv')
        df.to_csv(output_path, index=False)
        print(f"✓ Сохранено в: {output_path}")
        
    except FileNotFoundError:
        print(f"⚠ Файл не найден: {dataset_path}")

print(f"\n{'='*100}")
print("ВСЕ ДАТАСЕТЫ ОБРАБОТАНЫ!")
print('='*100)

