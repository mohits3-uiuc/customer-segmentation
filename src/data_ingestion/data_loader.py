"""
Data Loader for Customer Segmentation Pipeline
Handles loading, parsing, and initial processing of credit card transaction data.
"""

import os
import logging
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Union
import yaml
from pathlib import Path
import glob
import json
import polars as pl

from .sftp_connector import SFTPConnector
from .s3_connector import S3Connector

class DataLoader:
    """
    Handles data loading and initial processing for customer segmentation pipeline.
    """
    
    def __init__(self, config_path: str = "config/data_config.yaml"):
        """
        Initialize data loader with configuration.
        
        Args:
            config_path: Path to data configuration file
        """
        self.logger = logging.getLogger(__name__)
        self.config = self._load_config(config_path)
        self.schema_config = self.config.get('schema', {})
        self.processing_config = self.config.get('processing', {})
        
        # Initialize connectors
        self.sftp_connector = SFTPConnector(config_path)
        self.s3_connector = S3Connector()
        
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration from YAML file."""
        try:
            with open(config_path, 'r') as file:
                return yaml.safe_load(file)
        except FileNotFoundError:
            self.logger.error(f"Configuration file not found: {config_path}")
            raise
        except yaml.YAMLError as e:
            self.logger.error(f"Error parsing configuration file: {e}")
            raise
    
    def load_from_sftp(self, days_back: int = 7, 
                      local_directory: str = "data/raw") -> List[pd.DataFrame]:
        """
        Load data from SFTP server.
        
        Args:
            days_back: Number of days to look back for files
            local_directory: Local directory to save files
            
        Returns:
            List of DataFrames loaded from files
        """
        try:
            # Download latest files from SFTP
            local_files = self.sftp_connector.download_latest_files(
                local_directory=local_directory,
                days_back=days_back
            )
            
            # Load DataFrames from local files
            dataframes = []
            for file_path in local_files:
                df = self.load_from_file(file_path)
                if df is not None:
                    dataframes.append(df)
            
            self.logger.info(f"Successfully loaded {len(dataframes)} DataFrames from SFTP")
            return dataframes
            
        except Exception as e:
            self.logger.error(f"Failed to load data from SFTP: {e}")
            raise
    
    def load_from_s3(self, data_type: str = "raw", 
                    file_pattern: Optional[str] = None) -> List[pd.DataFrame]:
        """
        Load data from S3.
        
        Args:
            data_type: Type of data (raw, processed)
            file_pattern: Optional file pattern to filter
            
        Returns:
            List of DataFrames loaded from S3
        """
        try:
            # List files in S3
            s3_files = self.s3_connector.list_files(
                data_type=data_type,
                file_extension=".csv" if data_type == "raw" else ".parquet"
            )
            
            # Filter by pattern if specified
            if file_pattern:
                s3_files = [f for f in s3_files if file_pattern in f['filename']]
            
            # Load DataFrames
            dataframes = []
            for file_info in s3_files:
                if data_type == "raw":
                    # Download and load CSV
                    temp_file = f"/tmp/{file_info['filename']}"
                    if self.s3_connector.download_file(
                        file_info['filename'], temp_file, data_type
                    ):
                        df = self.load_from_file(temp_file)
                        if df is not None:
                            dataframes.append(df)
                        
                        # Clean up temp file
                        if os.path.exists(temp_file):
                            os.remove(temp_file)
                else:
                    # Load parquet directly
                    df = self.s3_connector.download_dataframe(
                        file_info['filename'], data_type, "parquet"
                    )
                    if df is not None:
                        dataframes.append(df)
            
            self.logger.info(f"Successfully loaded {len(dataframes)} DataFrames from S3")
            return dataframes
            
        except Exception as e:
            self.logger.error(f"Failed to load data from S3: {e}")
            raise
    
    def load_from_file(self, file_path: str) -> Optional[pd.DataFrame]:
        """
        Load data from a single file.
        
        Args:
            file_path: Path to the file
            
        Returns:
            DataFrame if successful, None otherwise
        """
        try:
            file_extension = Path(file_path).suffix.lower()
            
            if file_extension == '.csv':
                df = self._load_csv(file_path)
            elif file_extension == '.parquet':
                df = pd.read_parquet(file_path)
            elif file_extension == '.json':
                df = self._load_json(file_path)
            else:
                self.logger.error(f"Unsupported file format: {file_extension}")
                return None
            
            # Validate and clean the DataFrame
            df = self._validate_and_clean(df)
            
            if df is not None:
                self.logger.info(f"Successfully loaded {len(df)} records from {file_path}")
                
            return df
            
        except Exception as e:
            self.logger.error(f"Failed to load file {file_path}: {e}")
            return None
    
    def _load_csv(self, file_path: str) -> pd.DataFrame:
        """Load CSV file with proper data types."""
        # Get expected data types from configuration
        dtypes = self.schema_config.get('dtypes', {})
        
        # Read CSV with specified data types
        df = pd.read_csv(
            file_path,
            dtype={k: v for k, v in dtypes.items() if v not in ['datetime']},
            parse_dates=[k for k, v in dtypes.items() if v == 'datetime'],
            encoding=self.config.get('file_processing', {}).get('encoding', 'utf-8')
        )
        
        return df
    
    def _load_json(self, file_path: str) -> pd.DataFrame:
        """Load JSON file."""
        with open(file_path, 'r') as f:
            data = json.load(f)
        
        if isinstance(data, list):
            df = pd.DataFrame(data)
        elif isinstance(data, dict):
            df = pd.DataFrame([data])
        else:
            raise ValueError("JSON data must be a list or dictionary")
        
        return df
    
    def _validate_and_clean(self, df: pd.DataFrame) -> Optional[pd.DataFrame]:
        """
        Validate and clean the DataFrame.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Cleaned DataFrame or None if validation fails
        """
        try:
            original_size = len(df)
            
            # Check required columns
            required_columns = self.schema_config.get('required_columns', [])
            missing_columns = set(required_columns) - set(df.columns)
            
            if missing_columns:
                self.logger.error(f"Missing required columns: {missing_columns}")
                return None
            
            # Remove rows with missing required values
            for col in required_columns:
                df = df.dropna(subset=[col])
            
            # Validate data types
            df = self._enforce_data_types(df)
            
            # Remove duplicates
            df = df.drop_duplicates(subset=['transaction_id'], keep='first')
            
            # Filter out invalid transaction amounts
            if 'transaction_amount' in df.columns:
                df = df[df['transaction_amount'] > 0]
            
            # Filter by date range if specified
            if 'transaction_date' in df.columns:
                df = self._filter_by_date_range(df)
            
            cleaned_size = len(df)
            removed_count = original_size - cleaned_size
            
            if removed_count > 0:
                self.logger.info(f"Removed {removed_count} invalid records during cleaning")
            
            return df
            
        except Exception as e:
            self.logger.error(f"Failed to validate and clean data: {e}")
            return None
    
    def _enforce_data_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """Enforce expected data types."""
        dtypes = self.schema_config.get('dtypes', {})
        
        for column, expected_type in dtypes.items():
            if column in df.columns:
                try:
                    if expected_type == 'datetime':
                        df[column] = pd.to_datetime(df[column], errors='coerce')
                    elif expected_type == 'float64':
                        df[column] = pd.to_numeric(df[column], errors='coerce')
                    elif expected_type == 'int64':
                        df[column] = pd.to_numeric(df[column], errors='coerce', downcast='integer')
                    elif expected_type == 'string':
                        df[column] = df[column].astype(str)
                        
                except Exception as e:
                    self.logger.warning(f"Failed to convert {column} to {expected_type}: {e}")
        
        return df
    
    def _filter_by_date_range(self, df: pd.DataFrame) -> pd.DataFrame:
        """Filter DataFrame by date range."""
        date_ranges = self.config.get('data_quality', {}).get('date_ranges', {})
        
        if 'transaction_date' in date_ranges and 'transaction_date' in df.columns:
            date_config = date_ranges['transaction_date']
            
            if 'earliest' in date_config:
                earliest_date = pd.to_datetime(date_config['earliest'])
                df = df[df['transaction_date'] >= earliest_date]
            
            if 'latest' in date_config:
                latest_date = pd.to_datetime(date_config['latest'])
                df = df[df['transaction_date'] <= latest_date]
        
        return df
    
    def load_batch_files(self, file_directory: str, 
                        batch_size: int = 10000) -> pd.DataFrame:
        """
        Load multiple files in batches for memory efficiency.
        
        Args:
            file_directory: Directory containing files
            batch_size: Number of records per batch
            
        Returns:
            Combined DataFrame
        """
        try:
            file_pattern = os.path.join(file_directory, "*.csv")
            file_list = glob.glob(file_pattern)
            
            if not file_list:
                self.logger.warning(f"No CSV files found in {file_directory}")
                return pd.DataFrame()
            
            # Use Polars for efficient batch processing
            all_dataframes = []
            
            for file_path in file_list:
                try:
                    # Read with Polars for efficiency
                    pl_df = pl.read_csv(file_path, batch_size=batch_size)
                    pandas_df = pl_df.to_pandas()
                    
                    # Validate and clean
                    pandas_df = self._validate_and_clean(pandas_df)
                    if pandas_df is not None:
                        all_dataframes.append(pandas_df)
                        
                except Exception as e:
                    self.logger.error(f"Failed to process {file_path}: {e}")
                    continue
            
            if all_dataframes:
                combined_df = pd.concat(all_dataframes, ignore_index=True)
                self.logger.info(f"Successfully loaded {len(combined_df)} records from {len(file_list)} files")
                return combined_df
            else:
                return pd.DataFrame()
                
        except Exception as e:
            self.logger.error(f"Failed to load batch files: {e}")
            return pd.DataFrame()
    
    def save_to_s3(self, df: pd.DataFrame, s3_key: str, 
                  data_type: str = "processed") -> bool:
        """
        Save DataFrame to S3.
        
        Args:
            df: DataFrame to save
            s3_key: S3 key for the file
            data_type: Type of data (processed, raw, etc.)
            
        Returns:
            True if successful, False otherwise
        """
        try:
            success = self.s3_connector.upload_dataframe(
                df=df,
                s3_key=s3_key,
                data_type=data_type,
                file_format="parquet"
            )
            
            if success:
                self.logger.info(f"Successfully saved DataFrame to S3: {s3_key}")
            
            return success
            
        except Exception as e:
            self.logger.error(f"Failed to save DataFrame to S3: {e}")
            return False
    
    def get_data_summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Get summary statistics for the loaded data.
        
        Args:
            df: DataFrame to summarize
            
        Returns:
            Dictionary with summary statistics
        """
        try:
            summary = {
                'total_records': len(df),
                'total_customers': df['customer_id'].nunique() if 'customer_id' in df.columns else 0,
                'date_range': {
                    'earliest': df['transaction_date'].min().isoformat() if 'transaction_date' in df.columns else None,
                    'latest': df['transaction_date'].max().isoformat() if 'transaction_date' in df.columns else None
                },
                'missing_values': df.isnull().sum().to_dict(),
                'data_types': df.dtypes.astype(str).to_dict(),
                'memory_usage_mb': round(df.memory_usage(deep=True).sum() / (1024 * 1024), 2)
            }
            
            if 'transaction_amount' in df.columns:
                summary['transaction_stats'] = {
                    'total_amount': float(df['transaction_amount'].sum()),
                    'avg_amount': float(df['transaction_amount'].mean()),
                    'min_amount': float(df['transaction_amount'].min()),
                    'max_amount': float(df['transaction_amount'].max())
                }
            
            if 'merchant_category' in df.columns:
                summary['category_distribution'] = df['merchant_category'].value_counts().head(10).to_dict()
            
            return summary
            
        except Exception as e:
            self.logger.error(f"Failed to generate data summary: {e}")
            return {}


# Example usage and testing functions
if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Example usage
    data_loader = DataLoader()
    
    try:
        # Load data from local files (example)
        local_directory = "data/raw"
        if os.path.exists(local_directory):
            combined_df = data_loader.load_batch_files(local_directory)
            
            if not combined_df.empty:
                # Generate summary
                summary = data_loader.get_data_summary(combined_df)
                print("Data Summary:")
                print(json.dumps(summary, indent=2, default=str))
                
                # Save to S3
                s3_key = f"processed_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                data_loader.save_to_s3(combined_df, s3_key, "processed")
            else:
                print("No data loaded")
        else:
            print(f"Directory not found: {local_directory}")
            
    except Exception as e:
        print(f"Error: {e}")