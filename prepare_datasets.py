"""
Dataset Preparation Script for Intrusion Detection System
Author: Capstone Project Team
Description: Download and prepare NSL-KDD and CICIDS2017 datasets
"""

import os
import pandas as pd
import numpy as np
from urllib.request import urlretrieve
import zipfile


def download_nsl_kdd():
    """
    Download NSL-KDD dataset.
    
    The NSL-KDD dataset is an improved version of the KDD Cup 99 dataset.
    It addresses some of the inherent problems of the KDD Cup 99 dataset.
    """
    print("\n" + "="*80)
    print("DOWNLOADING NSL-KDD DATASET")
    print("="*80 + "\n")
    
    data_dir = 'data/nsl_kdd'
    os.makedirs(data_dir, exist_ok=True)
    
    # NSL-KDD dataset URLs (from official sources)
    urls = {
        'train': 'https://raw.githubusercontent.com/jmnwong/NSL-KDD-Dataset/master/KDDTrain%2B.txt',
        'test': 'https://raw.githubusercontent.com/jmnwong/NSL-KDD-Dataset/master/KDDTest%2B.txt'
    }
    
    # Column names for NSL-KDD dataset
    columns = [
        'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
        'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in',
        'num_compromised', 'root_shell', 'su_attempted', 'num_root', 'num_file_creations',
        'num_shells', 'num_access_files', 'num_outbound_cmds', 'is_host_login',
        'is_guest_login', 'count', 'srv_count', 'serror_rate', 'srv_serror_rate',
        'rerror_rate', 'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate',
        'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count',
        'dst_host_same_srv_rate', 'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
        'dst_host_srv_diff_host_rate', 'dst_host_serror_rate', 'dst_host_srv_serror_rate',
        'dst_host_rerror_rate', 'dst_host_srv_rerror_rate', 'label', 'difficulty'
    ]
    
    for name, url in urls.items():
        filepath = os.path.join(data_dir, f'{name}.txt')
        
        if os.path.exists(filepath):
            print(f"{name}.txt already exists, skipping download...")
        else:
            print(f"Downloading {name}.txt...")
            try:
                urlretrieve(url, filepath)
                print(f"Downloaded {name}.txt successfully")
            except Exception as e:
                print(f"Error downloading {name}.txt: {e}")
                print("Please download manually from:")
                print(f"  {url}")
                continue
        
        # Load and process the dataset
        print(f"Processing {name}.txt...")
        df = pd.read_csv(filepath, names=columns, header=None)
        
        # Remove difficulty column
        df = df.drop('difficulty', axis=1)
        
        # Save as CSV
        csv_path = os.path.join(data_dir, f'{name}.csv')
        df.to_csv(csv_path, index=False)
        print(f"Saved processed data to {csv_path}")
        print(f"Shape: {df.shape}")
        print(f"Labels: {df['label'].unique()}\n")
    
    print("NSL-KDD dataset preparation completed!\n")


def prepare_cicids_info():
    """
    Provide information about CICIDS2017 dataset.
    
    Note: CICIDS2017 is a large dataset (50GB+) and must be downloaded manually.
    """
    print("\n" + "="*80)
    print("CICIDS2017 DATASET INFORMATION")
    print("="*80 + "\n")
    
    print("The CICIDS2017 dataset is a comprehensive intrusion detection dataset")
    print("created by the Canadian Institute for Cybersecurity.")
    print("\nDataset Details:")
    print("  - Size: ~50GB (PCAP files and CSV files)")
    print("  - Duration: 5 days (July 3-7, 2017)")
    print("  - Features: 80+ network flow features")
    print("  - Attack Types: DoS, DDoS, Brute Force, Web Attack, Infiltration, Botnet")
    print("\nDownload Instructions:")
    print("  1. Visit: https://www.unb.ca/cic/datasets/ids-2017.html")
    print("  2. Download the CSV files for each day")
    print("  3. Place the CSV files in: data/cicids2017/")
    print("\nFiles to download:")
    print("  - Monday-WorkingHours.pcap_ISCX.csv (Normal traffic)")
    print("  - Tuesday-WorkingHours.pcap_ISCX.csv")
    print("  - Wednesday-workingHours.pcap_ISCX.csv")
    print("  - Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv")
    print("  - Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv")
    print("  - Friday-WorkingHours-Morning.pcap_ISCX.csv")
    print("  - Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv")
    print("  - Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv")
    
    print("\nAlternative: You can also use the preprocessed version from Kaggle:")
    print("  https://www.kaggle.com/datasets/cicdataset/cicids2017")
    print("\n" + "="*80 + "\n")


def merge_cicids_files():
    """
    Merge CICIDS2017 CSV files into a single dataset.
    
    This function assumes the CSV files have been downloaded to data/cicids2017/
    """
    print("\n" + "="*80)
    print("MERGING CICIDS2017 FILES")
    print("="*80 + "\n")
    
    data_dir = 'data/cicids2017'
    
    if not os.path.exists(data_dir):
        print(f"Directory {data_dir} does not exist.")
        print("Please download the CICIDS2017 dataset first.")
        return
    
    # List all CSV files
    csv_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
    
    if not csv_files:
        print(f"No CSV files found in {data_dir}")
        print("Please download the CICIDS2017 dataset.")
        return
    
    print(f"Found {len(csv_files)} CSV files:")
    for f in csv_files:
        print(f"  - {f}")
    
    # Merge all CSV files
    print("\nMerging files...")
    dfs = []
    
    for csv_file in csv_files:
        filepath = os.path.join(data_dir, csv_file)
        print(f"Loading {csv_file}...")
        
        try:
            df = pd.read_csv(filepath, encoding='utf-8', low_memory=False)
            print(f"  Shape: {df.shape}")
            dfs.append(df)
        except Exception as e:
            print(f"  Error loading {csv_file}: {e}")
    
    if not dfs:
        print("No data loaded. Please check the CSV files.")
        return
    
    # Concatenate all dataframes
    print("\nConcatenating dataframes...")
    merged_df = pd.concat(dfs, ignore_index=True)
    
    print(f"Merged dataset shape: {merged_df.shape}")
    print(f"Columns: {merged_df.columns.tolist()}")
    
    # Clean column names (remove leading/trailing spaces)
    merged_df.columns = merged_df.columns.str.strip()
    
    # Save merged dataset
    output_path = os.path.join(data_dir, 'cicids2017_merged.csv')
    print(f"\nSaving merged dataset to {output_path}...")
    merged_df.to_csv(output_path, index=False)
    
    print(f"Merged dataset saved successfully!")
    print(f"Total samples: {len(merged_df)}")
    
    # Display label distribution
    label_col = 'Label' if 'Label' in merged_df.columns else merged_df.columns[-1]
    print(f"\nLabel distribution:")
    print(merged_df[label_col].value_counts())
    
    print("\n" + "="*80 + "\n")


def analyze_dataset(dataset_path):
    """
    Analyze a dataset and display statistics.
    
    Args:
        dataset_path (str): Path to the dataset CSV file
    """
    print("\n" + "="*80)
    print(f"ANALYZING DATASET: {dataset_path}")
    print("="*80 + "\n")
    
    if not os.path.exists(dataset_path):
        print(f"Dataset not found: {dataset_path}")
        return
    
    # Load dataset
    print("Loading dataset...")
    df = pd.read_csv(dataset_path, low_memory=False)
    
    print(f"\nDataset Shape: {df.shape}")
    print(f"Number of samples: {df.shape[0]}")
    print(f"Number of features: {df.shape[1]}")
    
    # Display first few rows
    print("\nFirst 5 rows:")
    print(df.head())
    
    # Display column info
    print("\nColumn Information:")
    print(df.info())
    
    # Display label distribution
    label_col = 'label' if 'label' in df.columns else 'Label'
    if label_col in df.columns:
        print(f"\nLabel Distribution:")
        label_counts = df[label_col].value_counts()
        print(label_counts)
        
        print(f"\nLabel Percentages:")
        print(df[label_col].value_counts(normalize=True) * 100)
    
    # Check for missing values
    print("\nMissing Values:")
    missing = df.isnull().sum()
    if missing.sum() > 0:
        print(missing[missing > 0])
    else:
        print("No missing values found")
    
    # Check for infinite values
    print("\nInfinite Values:")
    inf_counts = np.isinf(df.select_dtypes(include=[np.number])).sum()
    if inf_counts.sum() > 0:
        print(inf_counts[inf_counts > 0])
    else:
        print("No infinite values found")
    
    print("\n" + "="*80 + "\n")


def main():
    """
    Main function to prepare datasets.
    """
    print("\n" + "="*80)
    print(" "*20 + "DATASET PREPARATION TOOL")
    print(" "*25 + "Capstone Project")
    print("="*80 + "\n")
    
    print("This script will help you prepare the datasets for training.")
    print("\nOptions:")
    print("  1. Download NSL-KDD dataset")
    print("  2. Show CICIDS2017 download instructions")
    print("  3. Merge CICIDS2017 CSV files")
    print("  4. Analyze a dataset")
    print("  5. All of the above")
    
    choice = input("\nEnter your choice (1-5): ").strip()
    
    if choice == '1' or choice == '5':
        download_nsl_kdd()
    
    if choice == '2' or choice == '5':
        prepare_cicids_info()
    
    if choice == '3' or choice == '5':
        merge_cicids_files()
    
    if choice == '4' or choice == '5':
        dataset_path = input("\nEnter dataset path to analyze: ").strip()
        if dataset_path:
            analyze_dataset(dataset_path)
    
    print("\nDataset preparation completed!")
    print("You can now use the prepared datasets for training.\n")


if __name__ == "__main__":
    main()

