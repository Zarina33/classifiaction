#!/usr/bin/env python3
"""
Детальная проверка всех кодов OperCode и их соответствия PurposeName
"""

import pandas as pd
from collections import defaultdict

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
print("СПРАВОЧНИК КОДОВ (credit_codes.txt)")
print("="*100)
print(f"Всего кодов в справочнике: {len(credit_codes)}\n")

# Загружаем исправленный датасет
df = pd.read_csv('/home/zarina/Work/RPA/final_dataset_corrected.csv')

print("="*100)
print("АНАЛИЗ ДАТАСЕТА")
print("="*100)
print(f"Всего строк в датасете: {len(df)}")
print(f"Уникальных OperCode: {df['OperCode'].nunique()}\n")

# Группируем по OperCode и PurposeName
opercode_mapping = df.groupby(['OperCode', 'PurposeName']).size().reset_index(name='Count')
opercode_mapping = opercode_mapping.sort_values('OperCode')

print("="*100)
print("ДЕТАЛЬНАЯ ПРОВЕРКА КАЖДОГО КОДА")
print("="*100)

all_correct = []
all_incorrect = []
missing_in_reference = []

for _, row in opercode_mapping.iterrows():
    opercode = row['OperCode']
    purpose_name = row['PurposeName']
    count = row['Count']
    
    opercode_str = str(opercode)
    
    # Очищаем от лишних пробелов для сравнения
    purpose_clean = ' '.join(str(purpose_name).split())
    
    if opercode_str in credit_codes:
        expected_name = credit_codes[opercode_str]
        expected_clean = ' '.join(expected_name.split())
        
        if purpose_clean == expected_clean:
            all_correct.append({
                'OperCode': opercode,
                'PurposeName': purpose_name,
                'Count': count,
                'Status': '✓'
            })
        else:
            all_incorrect.append({
                'OperCode': opercode,
                'Current': purpose_name,
                'Expected': expected_name,
                'Count': count,
                'Status': '✗'
            })
    else:
        missing_in_reference.append({
            'OperCode': opercode,
            'PurposeName': purpose_name,
            'Count': count,
            'Status': '?'
        })

# Выводим результаты
print(f"\n✓ ПРАВИЛЬНЫЕ КОДЫ: {len(all_correct)}")
print("-"*100)
for item in all_correct:
    print(f"{item['OperCode']:7} | {item['PurposeName'][:70]:<70} | {item['Count']:7} строк")

if all_incorrect:
    print(f"\n\n✗ НЕПРАВИЛЬНЫЕ КОДЫ: {len(all_incorrect)}")
    print("-"*100)
    for item in all_incorrect:
        print(f"\nOperCode: {item['OperCode']}")
        print(f"  Текущее:  '{item['Current']}'")
        print(f"  Должно:   '{item['Expected']}'")
        print(f"  Строк:    {item['Count']}")

if missing_in_reference:
    print(f"\n\n? КОДЫ ОТСУТСТВУЮТ В СПРАВОЧНИКЕ: {len(missing_in_reference)}")
    print("-"*100)
    for item in missing_in_reference:
        print(f"{item['OperCode']:7} | {item['PurposeName'][:70]:<70} | {item['Count']:7} строк")

# Статистика
print("\n" + "="*100)
print("ИТОГОВАЯ СТАТИСТИКА")
print("="*100)
total_records = len(df)
correct_records = sum([item['Count'] for item in all_correct])
incorrect_records = sum([item['Count'] for item in all_incorrect]) if all_incorrect else 0
missing_records = sum([item['Count'] for item in missing_in_reference]) if missing_in_reference else 0

print(f"Всего строк в датасете:        {total_records:>10}")
print(f"Строк с правильными кодами:    {correct_records:>10} ({correct_records/total_records*100:.2f}%)")
if incorrect_records > 0:
    print(f"Строк с неправильными кодами:  {incorrect_records:>10} ({incorrect_records/total_records*100:.2f}%)")
if missing_records > 0:
    print(f"Строк с отсутствующими кодами: {missing_records:>10} ({missing_records/total_records*100:.2f}%)")

# Проверяем, есть ли в справочнике коды, которых нет в датасете
print("\n" + "="*100)
print("КОДЫ ИЗ СПРАВОЧНИКА, КОТОРЫЕ НЕ ИСПОЛЬЗУЮТСЯ В ДАТАСЕТЕ")
print("="*100)

used_codes = set(str(code) for code in df['OperCode'].unique())
unused_codes = []

for code in credit_codes.keys():
    if code not in used_codes:
        unused_codes.append({
            'Code': code,
            'Name': credit_codes[code]
        })

if unused_codes:
    print(f"Найдено неиспользуемых кодов: {len(unused_codes)}\n")
    for item in unused_codes:
        print(f"{item['Code']:7} | {item['Name']}")
else:
    print("Все коды из справочника используются в датасете")

print("\n" + "="*100)
print("ПРОВЕРКА ЗАВЕРШЕНА")
print("="*100)

