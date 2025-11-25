#!/usr/bin/env python3
"""
Финальная проверка исправленного датасета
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

print("="*100)
print("ФИНАЛЬНАЯ ПРОВЕРКА ИСПРАВЛЕННОГО ДАТАСЕТА")
print("="*100)

# Загружаем финальный исправленный датасет
df = pd.read_csv('/home/zarina/Work/RPA/final_dataset_fixed.csv')

print(f"\nВсего строк в датасете: {len(df)}")
print(f"Уникальных OperCode: {df['OperCode'].nunique()}")

# Проверяем наличие 'does not exist'
does_not_exist_count = len(df[df['PurposeName'] == 'does not exist'])
print(f"\nСтрок с 'does not exist': {does_not_exist_count}")

if does_not_exist_count == 0:
    print("✓✓✓ ОТЛИЧНО! Все коды исправлены! ✓✓✓")
else:
    print("⚠ Еще остались проблемы:")
    problem_codes = df[df['PurposeName'] == 'does not exist'].groupby('OperCode').size()
    for code, count in problem_codes.items():
        print(f"  {code}: {count} строк")

# Проверяем, что удален код 100201
count_100201 = len(df[df['OperCode'] == 100201])
print(f"\nСтрок с OperCode 100201: {count_100201}")
if count_100201 == 0:
    print("✓ Код 100201 успешно удален")
else:
    print(f"⚠ Код 100201 еще присутствует ({count_100201} строк)")

# Проверяем исправленные коды
codes_to_check = {
    41302: 41301,
    42002: 42001,
    70300: 70301,
    80102: 80101,
    80202: 80201,
    80302: 80301,
    80502: 80501,
    90402: 90401
}

print("\n" + "="*100)
print("ПРОВЕРКА ЗАМЕНЕННЫХ КОДОВ")
print("="*100)

all_ok = True
for old_code, new_code in codes_to_check.items():
    count_old = len(df[df['OperCode'] == old_code])
    count_new = len(df[df['OperCode'] == new_code])
    
    if count_old > 0:
        print(f"⚠ {old_code}: еще осталось {count_old} строк")
        all_ok = False
    else:
        if count_new > 0:
            purpose = df[df['OperCode'] == new_code]['PurposeName'].iloc[0]
            print(f"✓ {old_code} → {new_code}: {count_new} строк | {purpose[:60]}")

if all_ok:
    print("\n✓✓✓ ВСЕ ЗАМЕНЫ ВЫПОЛНЕНЫ КОРРЕКТНО! ✓✓✓")

# Проверяем все коды на соответствие справочнику
print("\n" + "="*100)
print("ПРОВЕРКА ВСЕХ КОДОВ НА СООТВЕТСТВИЕ СПРАВОЧНИКУ")
print("="*100)

opercode_mapping = df.groupby(['OperCode', 'PurposeName']).size().reset_index(name='Count')

all_correct = []
all_incorrect = []
missing_in_reference = []

for _, row in opercode_mapping.iterrows():
    opercode = row['OperCode']
    purpose_name = row['PurposeName']
    count = row['Count']
    
    opercode_str = str(opercode)
    purpose_clean = ' '.join(str(purpose_name).split())
    
    if opercode_str in credit_codes:
        expected_name = credit_codes[opercode_str]
        expected_clean = ' '.join(expected_name.split())
        
        if purpose_clean == expected_clean:
            all_correct.append({'OperCode': opercode, 'Count': count})
        else:
            all_incorrect.append({
                'OperCode': opercode,
                'Current': purpose_name,
                'Expected': expected_name,
                'Count': count
            })
    else:
        missing_in_reference.append({
            'OperCode': opercode,
            'PurposeName': purpose_name,
            'Count': count
        })

correct_records = sum([item['Count'] for item in all_correct])
incorrect_records = sum([item['Count'] for item in all_incorrect]) if all_incorrect else 0
missing_records = sum([item['Count'] for item in missing_in_reference]) if missing_in_reference else 0

print(f"\n✓ Правильных кодов: {len(all_correct)}")
print(f"  Строк с правильными кодами: {correct_records} ({correct_records/len(df)*100:.2f}%)")

if all_incorrect:
    print(f"\n✗ Неправильных кодов: {len(all_incorrect)}")
    print(f"  Строк с неправильными кодами: {incorrect_records} ({incorrect_records/len(df)*100:.2f}%)")
    for item in all_incorrect:
        print(f"\n  OperCode: {item['OperCode']}")
        print(f"    Текущее:  '{item['Current']}'")
        print(f"    Должно:   '{item['Expected']}'")
        print(f"    Строк:    {item['Count']}")

if missing_in_reference:
    print(f"\n? Кодов отсутствует в справочнике: {len(missing_in_reference)}")
    print(f"  Строк с отсутствующими кодами: {missing_records} ({missing_records/len(df)*100:.2f}%)")
    for item in missing_in_reference:
        print(f"  {item['OperCode']}: {item['Count']} строк")

print("\n" + "="*100)
if does_not_exist_count == 0 and count_100201 == 0 and all_ok and len(all_incorrect) == 0:
    print("🎉🎉🎉 ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ УСПЕШНО! 🎉🎉🎉")
    print("Датасет полностью готов к использованию!")
else:
    print("⚠ Найдены проблемы, требующие исправления")
print("="*100)

