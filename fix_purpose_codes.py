#!/usr/bin/env python3
"""
Script to fix opercode 10151 PurposeName and validate all opercode-purposename mappings
"""

import pandas as pd
import re

# Load the credit codes mapping
credit_codes = {}
with open('/home/zarina/Work/RPA/dataset/credit_codes.txt', 'r', encoding='utf-8') as f:
    lines = f.readlines()
    for line in lines[1:]:  # Skip header
        line = line.strip()
        if line:
            parts = line.split('\t')
            if len(parts) >= 2:
                code = parts[0].strip()
                name = parts[1].strip()
                credit_codes[code] = name

print("Loaded credit codes mapping:")
print(f"Total codes: {len(credit_codes)}")
print(f"\n10151 should be: '{credit_codes.get('10151', 'NOT FOUND')}'")

# Process both datasets
datasets = [
    '/home/zarina/Work/RPA/data/dataset_with_purposes.csv',
    '/home/zarina/Work/RPA/final_dataset.csv'
]

for dataset_path in datasets:
    print(f"\n{'='*80}")
    print(f"Processing: {dataset_path}")
    print('='*80)
    
    # Read the dataset
    df = pd.read_csv(dataset_path)
    
    print(f"Total rows: {len(df)}")
    
    # Find rows with opercode 10151 and "does not exist"
    mask_10151 = (df['OperCode'] == 10151) & (df['PurposeName'] == 'does not exist')
    count_10151 = mask_10151.sum()
    print(f"\nRows with OperCode=10151 and PurposeName='does not exist': {count_10151}")
    
    if count_10151 > 0:
        print(f"Fixing these rows...")
        df.loc[mask_10151, 'PurposeName'] = 'Прочие покупки'
        print(f"✓ Fixed {count_10151} rows")
    
    # Validate all opercode-purposename mappings
    print(f"\n{'='*80}")
    print("VALIDATION: Checking all OperCode-PurposeName mappings")
    print('='*80)
    
    unique_opcodes = df['OperCode'].unique()
    print(f"Unique OperCodes in dataset: {len(unique_opcodes)}")
    
    mismatches = []
    correct_mappings = []
    
    for opercode in sorted(unique_opcodes):
        opercode_str = str(opercode)
        # Get all unique purpose names for this opercode
        purpose_names = df[df['OperCode'] == opercode]['PurposeName'].unique()
        
        # Expected purpose name from credit_codes
        expected_name = credit_codes.get(opercode_str, 'NOT IN MAPPING')
        
        for purpose_name in purpose_names:
            # Clean up the purpose name for comparison (remove extra spaces, tabs, newlines)
            purpose_clean = ' '.join(str(purpose_name).split())
            expected_clean = ' '.join(str(expected_name).split())
            
            if purpose_clean != expected_clean:
                count = len(df[(df['OperCode'] == opercode) & (df['PurposeName'] == purpose_name)])
                mismatches.append({
                    'OperCode': opercode,
                    'Current_PurposeName': purpose_name,
                    'Expected_PurposeName': expected_name,
                    'Count': count
                })
            else:
                count = len(df[(df['OperCode'] == opercode) & (df['PurposeName'] == purpose_name)])
                correct_mappings.append({
                    'OperCode': opercode,
                    'PurposeName': purpose_name,
                    'Count': count
                })
    
    print(f"\n✓ CORRECT MAPPINGS: {len(correct_mappings)}")
    if correct_mappings:
        print("\nSample of correct mappings (first 10):")
        for item in correct_mappings[:10]:
            print(f"  {item['OperCode']:6} → {item['PurposeName'][:60]} ({item['Count']} rows)")
    
    print(f"\n✗ MISMATCHES FOUND: {len(mismatches)}")
    if mismatches:
        print("\nAll mismatches:")
        for item in mismatches:
            print(f"\n  OperCode: {item['OperCode']}")
            print(f"  Current:  '{item['Current_PurposeName']}'")
            print(f"  Expected: '{item['Expected_PurposeName']}'")
            print(f"  Rows affected: {item['Count']}")
    
    # Save the corrected dataset
    output_path = dataset_path.replace('.csv', '_corrected.csv')
    df.to_csv(output_path, index=False)
    print(f"\n✓ Saved corrected dataset to: {output_path}")

print(f"\n{'='*80}")
print("COMPLETED")
print('='*80)

