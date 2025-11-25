#!/usr/bin/env python3
"""
Проверка всех финальных датасетов
"""

import pandas as pd
import os

datasets = [
    'final_dataset_fixed.csv',
    'data/dataset_with_purposes_final.csv',
    'data/dataset_with_purposes_corrected_final.csv'
]

print("="*100)
print("ПРОВЕРКА ВСЕХ ФИНАЛЬНЫХ ДАТАСЕТОВ")
print("="*100)

for dataset_path in datasets:
    full_path = f'/home/zarina/Work/RPA/{dataset_path}'
    
    if not os.path.exists(full_path):
        print(f"\n⚠ Файл не найден: {dataset_path}")
        continue
    
    print(f"\n{'='*100}")
    print(f"Датасет: {dataset_path}")
    print('='*100)
    
    df = pd.read_csv(full_path)
    
    # Базовая статистика
    print(f"  Всего строк: {len(df):,}")
    print(f"  Уникальных OperCode: {df['OperCode'].nunique()}")
    
    # Проверка на 'does not exist'
    does_not_exist = len(df[df['PurposeName'] == 'does not exist'])
    if does_not_exist == 0:
        print(f"  ✅ 'does not exist': 0 (отлично!)")
    else:
        print(f"  ⚠ 'does not exist': {does_not_exist}")
    
    # Проверка на код 100201
    code_100201 = len(df[df['OperCode'] == 100201])
    if code_100201 == 0:
        print(f"  ✅ OperCode 100201: 0 (удален)")
    else:
        print(f"  ⚠ OperCode 100201: {code_100201}")
    
    # Проверка на старые коды, заканчивающиеся на 2
    old_codes = [41302, 42002, 70300, 80102, 80202, 80302, 80502, 90402]
    found_old = []
    for code in old_codes:
        count = len(df[df['OperCode'] == code])
        if count > 0:
            found_old.append(f"{code}: {count}")
    
    if not found_old:
        print(f"  ✅ Старые коды на '2': отсутствуют")
    else:
        print(f"  ⚠ Найдены старые коды: {', '.join(found_old)}")
    
    # Размер файла
    file_size = os.path.getsize(full_path) / (1024 * 1024)  # В MB
    print(f"  📊 Размер файла: {file_size:.1f} MB")

print(f"\n{'='*100}")
print("ПРОВЕРКА ЗАВЕРШЕНА")
print('='*100)

