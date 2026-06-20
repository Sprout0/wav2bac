import pandas as pd
import os

paths = [
    r'c:\Users\Moon\Desktop\DL_Project\code\Phase_2_Training\phase2_train_meta_final.csv',
    r'c:\Users\Moon\Desktop\DL_Project\data\phase2_train_meta_final.csv',
    r'c:\Users\Moon\Desktop\DL_Project\code\Phase_2_Training\phase2_train_meta_alc_split.csv',
    r'c:\Users\Moon\Desktop\DL_Project\data\phase2_train_meta_alc_split.csv'
]

for p in paths:
    if os.path.exists(p):
        try:
            df = pd.read_csv(p)
            orig_len = len(df)
            df_clean = df[~df['file_path'].astype(str).str.contains('_s1_')]
            df_clean.to_csv(p, index=False)
            print(f'Cleaned {os.path.basename(p)}: {orig_len} -> {len(df_clean)} rows')
        except Exception as e:
            print(f"Error processing {p}: {e}")
    else:
        print(f"File not found: {p}")
