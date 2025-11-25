#!/usr/bin/env python3
"""
Исправление кодов:
1. Коды, заканчивающиеся на 2 → меняем на 1 и берем значение из справочника
2. OperCode 100201 → удаляем все строки
"""

import pandas as pd

# Загружаем справочник кодов
credit_codes = {}
with open('/home/zarina/Work/RPA/dataset/credit_codes.txt', 'r', encoding='utf-8') as f:
    lines = f.readlines()
    for line in lines[1:]:  # Пропускаем заголовок
        line = line.strip()
        if line:
            parts = line.split('\t')
            if len(parts) >= 2:
                code = parts[0].strip()
                name = parts[1].strip()
                credit_codes[code] = name

print("="*100)
print("ИСПРАВЛЕНИЕ КОДОВ")
print("="*100)

# Загружаем исправленный датасет
df = pd.read_csv('/home/zarina/Work/RPA/data/final_dataset_corrected.csv')
print(f"\nИсходный датасет: {len(df)} строк")

# Коды, которые нужно исправить (заканчиваются на 2 → меняем на 1)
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

print("\n" + "-"*100)
print("ЗАМЕНА КОДОВ (заканчивающиеся на 2 → на 1)")
print("-"*100)

for old_code, new_code in codes_to_fix.items():
    count = len(df[df['OperCode'] == old_code])
    if count > 0:
        new_purpose = credit_codes.get(str(new_code), 'NOT FOUND')
        print(f"\n{old_code} → {new_code}")
        print(f"  Новое значение: {new_purpose}")
        print(f"  Количество строк: {count}")
        
        # Меняем OperCode
        df.loc[df['OperCode'] == old_code, 'OperCode'] = new_code
        # Меняем PurposeName
        df.loc[df['OperCode'] == new_code, 'PurposeName'] = new_purpose

print("\n" + "-"*100)
print("УДАЛЕНИЕ СТРОК С OPERCODE 100201")
print("-"*100)

count_100201 = len(df[df['OperCode'] == 100201])
print(f"\nСтрок с OperCode 100201: {count_100201}")

if count_100201 > 0:
    # Удаляем строки с OperCode 100201
    df = df[df['OperCode'] != 100201]
    print(f"✓ Удалено {count_100201} строк")

print(f"\nИтоговый датасет: {len(df)} строк")

# Сохраняем финальный датасет
output_path = '/home/zarina/Work/RPA/final_dataset_fixed.csv'
df.to_csv(output_path, index=False)
print(f"\n✓ Сохранено в: {output_path}")

# Проверка - выводим статистику по всем кодам
print("\n" + "="*100)
print("ФИНАЛЬНАЯ ПРОВЕРКА")
print("="*100)

# Проверяем, остались ли коды "does not exist"
does_not_exist_count = len(df[df['PurposeName'] == 'does not exist'])
print(f"\nСтрок с 'does not exist': {does_not_exist_count}")

if does_not_exist_count == 0:
    print("✓ Отлично! Все коды исправлены!")
else:
    print("⚠ Еще остались коды 'does not exist':")
    problem_codes = df[df['PurposeName'] == 'does not exist'].groupby('OperCode').size()
    for code, count in problem_codes.items():
        print(f"  {code}: {count} строк")

# Статистика по уникальным кодам
print(f"\nУникальных OperCode: {df['OperCode'].nunique()}")
print(f"Всего строк: {len(df)}")

# Проверяем исправленные коды
print("\n" + "-"*100)
print("ПРОВЕРКА ИСПРАВЛЕННЫХ КОДОВ")
print("-"*100)

for old_code, new_code in codes_to_fix.items():
    count_old = len(df[df['OperCode'] == old_code])
    count_new = len(df[df['OperCode'] == new_code])
    
    if count_old > 0:
        print(f"⚠ {old_code}: еще осталось {count_old} строк (должно быть 0)")
    else:
        print(f"✓ {old_code}: исправлено (0 строк)")
    
    if count_new > 0:
        purpose = df[df['OperCode'] == new_code]['PurposeName'].iloc[0]
        print(f"  → {new_code}: {count_new} строк | {purpose}")

print("\n" + "="*100)
print("ГОТОВО!")
print("="*100)

