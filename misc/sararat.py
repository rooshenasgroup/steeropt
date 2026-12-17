import os
import pandas as pd
from pathlib import Path


def count_matches(directory: str) -> dict:
    """
    Count how many 'match' values are 'yes' across all CSV files in a directory.
    
    Args:
        directory: Path to directory containing CSV files
        
    Returns:
        Dictionary with match counts and statistics
    """
    directory = Path(directory)
    
    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")
    
    csv_files = list(directory.glob("*.csv"))
    
    if not csv_files:
        raise ValueError(f"No CSV files found in {directory}")
    
    total_rows = 0
    total_yes = 0
    file_stats = []
    
    for csv_file in csv_files:
        df = pd.read_csv(csv_file)
        
        if 'match' not in df.columns:
            print(f"Warning: 'match' column not found in {csv_file.name}, skipping...")
            continue
        
        file_rows = len(df)
        file_yes = (df['match'].str.lower() == 'yes').sum()
        
        total_rows += file_rows
        total_yes += file_yes
        
        file_stats.append({
            'file': csv_file.name,
            'total': file_rows,
            'yes_count': file_yes,
            'percentage': (file_yes / file_rows * 100) if file_rows > 0 else 0
        })
    
    return {
        'total_datapoints': total_rows,
        'total_yes': total_yes,
        'total_no': total_rows - total_yes,
        'percentage_yes': (total_yes / total_rows * 100) if total_rows > 0 else 0,
        'files_processed': len(file_stats),
        'per_file_stats': file_stats
    }


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Count 'yes' matches across CSV files")
    parser.add_argument('directory', help="Directory containing CSV files")
    parser.add_argument('--detailed', '-d', action='store_true', help="Show per-file breakdown")
    
    args = parser.parse_args()
    
    results = count_matches(args.directory)
    
    print("\n" + "=" * 50)
    print("MATCH COUNT RESULTS")
    print("=" * 50)
    print(f"Files processed: {results['files_processed']}")
    print(f"Total datapoints: {results['total_datapoints']}")
    print(f"Total 'yes' matches: {results['total_yes']}")
    print(f"Total 'no' matches: {results['total_no']}")
    print(f"Match rate: {results['percentage_yes']:.2f}%")
    print("=" * 50)
    
    if args.detailed and results['per_file_stats']:
        print("\nPer-file breakdown:")
        print("-" * 50)
        for stat in results['per_file_stats']:
            print(f"  {stat['file']}: {stat['yes_count']}/{stat['total']} ({stat['percentage']:.2f}%)")


if __name__ == "__main__":
    main()