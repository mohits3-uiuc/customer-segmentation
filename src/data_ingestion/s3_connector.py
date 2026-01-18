"""
AWS S3 Connector for Customer Segmentation Data
Handles file uploads, downloads, and management in AWS S3.
"""

import os
import logging
from datetime import datetime
from typing import List, Optional, Dict, Any, Union
import boto3
from botocore.exceptions import ClientError, NoCredentialsError
import pandas as pd
from pathlib import Path
import yaml
import json

class S3Connector:
    """
    Handles AWS S3 operations for customer segmentation data pipeline.
    """
    
    def __init__(self, config_path: str = "config/aws_config.yaml"):
        """
        Initialize S3 connector with AWS configuration.
        
        Args:
            config_path: Path to AWS configuration file
        """
        self.logger = logging.getLogger(__name__)
        self.config = self._load_config(config_path)
        self.s3_config = self.config.get('s3', {})
        
        # Initialize S3 client
        self._initialize_s3_client()
        
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load AWS configuration from YAML file."""
        try:
            with open(config_path, 'r') as file:
                return yaml.safe_load(file)
        except FileNotFoundError:
            self.logger.error(f"AWS configuration file not found: {config_path}")
            raise
        except yaml.YAMLError as e:
            self.logger.error(f"Error parsing AWS configuration file: {e}")
            raise
    
    def _initialize_s3_client(self):
        """Initialize S3 client with AWS credentials."""
        try:
            aws_config = self.config.get('aws', {})
            
            self.s3_client = boto3.client(
                's3',
                region_name=aws_config.get('region', 'us-east-1'),
                aws_access_key_id=os.getenv('AWS_ACCESS_KEY_ID'),
                aws_secret_access_key=os.getenv('AWS_SECRET_ACCESS_KEY')
            )
            
            self.s3_resource = boto3.resource(
                's3',
                region_name=aws_config.get('region', 'us-east-1'),
                aws_access_key_id=os.getenv('AWS_ACCESS_KEY_ID'),
                aws_secret_access_key=os.getenv('AWS_SECRET_ACCESS_KEY')
            )
            
            # Test connection
            self.s3_client.head_bucket(Bucket=self.s3_config['bucket_name'])
            self.logger.info(f"Successfully connected to S3 bucket: {self.s3_config['bucket_name']}")
            
        except NoCredentialsError:
            self.logger.error("AWS credentials not found")
            raise
        except ClientError as e:
            self.logger.error(f"Failed to connect to S3: {e}")
            raise
    
    def upload_file(self, local_file_path: str, s3_key: str, 
                   data_type: str = "raw") -> bool:
        """
        Upload a file to S3.
        
        Args:
            local_file_path: Local path to the file
            s3_key: S3 key (path) for the file
            data_type: Type of data (raw, processed, models, etc.)
            
        Returns:
            True if upload successful, False otherwise
        """
        try:
            # Add appropriate prefix based on data type
            prefix = self._get_prefix(data_type)
            full_s3_key = f"{prefix}{s3_key}"
            
            # Upload file with metadata
            extra_args = {
                'Metadata': {
                    'upload_date': datetime.now().isoformat(),
                    'data_type': data_type,
                    'original_filename': os.path.basename(local_file_path)
                }
            }
            
            self.s3_client.upload_file(
                local_file_path,
                self.s3_config['bucket_name'],
                full_s3_key,
                ExtraArgs=extra_args
            )
            
            self.logger.info(f"Successfully uploaded {local_file_path} to s3://{self.s3_config['bucket_name']}/{full_s3_key}")
            return True
            
        except ClientError as e:
            self.logger.error(f"Failed to upload {local_file_path}: {e}")
            return False
        except FileNotFoundError:
            self.logger.error(f"Local file not found: {local_file_path}")
            return False
    
    def download_file(self, s3_key: str, local_file_path: str, 
                     data_type: str = "raw") -> bool:
        """
        Download a file from S3.
        
        Args:
            s3_key: S3 key (path) for the file
            local_file_path: Local path to save the file
            data_type: Type of data (raw, processed, models, etc.)
            
        Returns:
            True if download successful, False otherwise
        """
        try:
            # Add appropriate prefix based on data type
            prefix = self._get_prefix(data_type)
            full_s3_key = f"{prefix}{s3_key}"
            
            # Create local directory if it doesn't exist
            Path(local_file_path).parent.mkdir(parents=True, exist_ok=True)
            
            self.s3_client.download_file(
                self.s3_config['bucket_name'],
                full_s3_key,
                local_file_path
            )
            
            self.logger.info(f"Successfully downloaded s3://{self.s3_config['bucket_name']}/{full_s3_key} to {local_file_path}")
            return True
            
        except ClientError as e:
            self.logger.error(f"Failed to download {s3_key}: {e}")
            return False
    
    def upload_dataframe(self, df: pd.DataFrame, s3_key: str, 
                        data_type: str = "processed", 
                        file_format: str = "parquet") -> bool:
        """
        Upload a pandas DataFrame to S3.
        
        Args:
            df: DataFrame to upload
            s3_key: S3 key (path) for the file
            data_type: Type of data (raw, processed, models, etc.)
            file_format: File format (parquet, csv)
            
        Returns:
            True if upload successful, False otherwise
        """
        try:
            # Add appropriate prefix and extension
            prefix = self._get_prefix(data_type)
            if not s3_key.endswith(f".{file_format}"):
                s3_key = f"{s3_key}.{file_format}"
            full_s3_key = f"{prefix}{s3_key}"
            
            # Create temporary file
            temp_file = f"/tmp/{os.path.basename(s3_key)}"
            
            if file_format == "parquet":
                df.to_parquet(temp_file, index=False)
            elif file_format == "csv":
                df.to_csv(temp_file, index=False)
            else:
                raise ValueError(f"Unsupported file format: {file_format}")
            
            # Upload temporary file
            success = self.upload_file(temp_file, s3_key, data_type)
            
            # Clean up temporary file
            if os.path.exists(temp_file):
                os.remove(temp_file)
            
            return success
            
        except Exception as e:
            self.logger.error(f"Failed to upload DataFrame: {e}")
            return False
    
    def download_dataframe(self, s3_key: str, data_type: str = "processed", 
                          file_format: str = "parquet") -> Optional[pd.DataFrame]:
        """
        Download a file from S3 as a pandas DataFrame.
        
        Args:
            s3_key: S3 key (path) for the file
            data_type: Type of data (raw, processed, models, etc.)
            file_format: File format (parquet, csv)
            
        Returns:
            DataFrame if successful, None otherwise
        """
        try:
            # Create temporary file
            temp_file = f"/tmp/{os.path.basename(s3_key)}"
            
            # Download file
            if not self.download_file(s3_key, temp_file, data_type):
                return None
            
            # Load DataFrame
            if file_format == "parquet":
                df = pd.read_parquet(temp_file)
            elif file_format == "csv":
                df = pd.read_csv(temp_file)
            else:
                raise ValueError(f"Unsupported file format: {file_format}")
            
            # Clean up temporary file
            if os.path.exists(temp_file):
                os.remove(temp_file)
            
            self.logger.info(f"Successfully loaded DataFrame with shape {df.shape}")
            return df
            
        except Exception as e:
            self.logger.error(f"Failed to download DataFrame: {e}")
            return None
    
    def list_files(self, data_type: str = "raw", 
                  file_extension: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        List files in S3 bucket.
        
        Args:
            data_type: Type of data (raw, processed, models, etc.)
            file_extension: Optional file extension filter
            
        Returns:
            List of file information dictionaries
        """
        try:
            prefix = self._get_prefix(data_type)
            
            response = self.s3_client.list_objects_v2(
                Bucket=self.s3_config['bucket_name'],
                Prefix=prefix
            )
            
            files = []
            if 'Contents' in response:
                for obj in response['Contents']:
                    key = obj['Key']
                    
                    # Apply file extension filter if specified
                    if file_extension and not key.endswith(file_extension):
                        continue
                    
                    files.append({
                        'key': key,
                        'filename': os.path.basename(key),
                        'size_bytes': obj['Size'],
                        'last_modified': obj['LastModified'],
                        'etag': obj['ETag'].strip('"')
                    })
            
            self.logger.info(f"Found {len(files)} files with prefix {prefix}")
            return files
            
        except ClientError as e:
            self.logger.error(f"Failed to list files: {e}")
            return []
    
    def delete_file(self, s3_key: str, data_type: str = "raw") -> bool:
        """
        Delete a file from S3.
        
        Args:
            s3_key: S3 key (path) for the file
            data_type: Type of data (raw, processed, models, etc.)
            
        Returns:
            True if deletion successful, False otherwise
        """
        try:
            prefix = self._get_prefix(data_type)
            full_s3_key = f"{prefix}{s3_key}"
            
            self.s3_client.delete_object(
                Bucket=self.s3_config['bucket_name'],
                Key=full_s3_key
            )
            
            self.logger.info(f"Successfully deleted s3://{self.s3_config['bucket_name']}/{full_s3_key}")
            return True
            
        except ClientError as e:
            self.logger.error(f"Failed to delete {s3_key}: {e}")
            return False
    
    def create_presigned_url(self, s3_key: str, data_type: str = "raw", 
                           expiration: int = 3600) -> Optional[str]:
        """
        Create a presigned URL for temporary access to S3 object.
        
        Args:
            s3_key: S3 key (path) for the file
            data_type: Type of data (raw, processed, models, etc.)
            expiration: URL expiration time in seconds
            
        Returns:
            Presigned URL if successful, None otherwise
        """
        try:
            prefix = self._get_prefix(data_type)
            full_s3_key = f"{prefix}{s3_key}"
            
            url = self.s3_client.generate_presigned_url(
                'get_object',
                Params={'Bucket': self.s3_config['bucket_name'], 'Key': full_s3_key},
                ExpiresIn=expiration
            )
            
            self.logger.info(f"Generated presigned URL for {full_s3_key}")
            return url
            
        except ClientError as e:
            self.logger.error(f"Failed to create presigned URL: {e}")
            return None
    
    def copy_file(self, source_key: str, dest_key: str, 
                 source_type: str = "raw", dest_type: str = "processed") -> bool:
        """
        Copy a file within S3 bucket.
        
        Args:
            source_key: Source S3 key
            dest_key: Destination S3 key
            source_type: Source data type
            dest_type: Destination data type
            
        Returns:
            True if copy successful, False otherwise
        """
        try:
            source_prefix = self._get_prefix(source_type)
            dest_prefix = self._get_prefix(dest_type)
            
            copy_source = {
                'Bucket': self.s3_config['bucket_name'],
                'Key': f"{source_prefix}{source_key}"
            }
            
            self.s3_client.copy_object(
                CopySource=copy_source,
                Bucket=self.s3_config['bucket_name'],
                Key=f"{dest_prefix}{dest_key}",
                MetadataDirective='COPY'
            )
            
            self.logger.info(f"Successfully copied {source_key} to {dest_key}")
            return True
            
        except ClientError as e:
            self.logger.error(f"Failed to copy file: {e}")
            return False
    
    def _get_prefix(self, data_type: str) -> str:
        """
        Get S3 prefix based on data type.
        
        Args:
            data_type: Type of data
            
        Returns:
            S3 prefix string
        """
        prefix_map = {
            "raw": self.s3_config.get('raw_data_prefix', 'raw-data/'),
            "processed": self.s3_config.get('processed_data_prefix', 'processed-data/'),
            "models": self.s3_config.get('model_artifacts_prefix', 'models/'),
            "monitoring": self.s3_config.get('monitoring_data_prefix', 'monitoring/')
        }
        
        return prefix_map.get(data_type, 'raw-data/')
    
    def get_bucket_size(self) -> Dict[str, Any]:
        """
        Get bucket size information.
        
        Returns:
            Dictionary with bucket size information
        """
        try:
            bucket = self.s3_resource.Bucket(self.s3_config['bucket_name'])
            
            total_size = 0
            object_count = 0
            
            for obj in bucket.objects.all():
                total_size += obj.size
                object_count += 1
            
            return {
                'bucket_name': self.s3_config['bucket_name'],
                'total_size_bytes': total_size,
                'total_size_mb': round(total_size / (1024 * 1024), 2),
                'object_count': object_count
            }
            
        except ClientError as e:
            self.logger.error(f"Failed to get bucket size: {e}")
            return {}


# Example usage and testing functions
if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Example usage
    s3_connector = S3Connector()
    
    try:
        # List files in raw data
        raw_files = s3_connector.list_files(data_type="raw", file_extension=".csv")
        print(f"Found {len(raw_files)} raw CSV files:")
        for file_info in raw_files:
            print(f"  - {file_info['filename']} ({file_info['size_bytes']} bytes)")
        
        # Get bucket information
        bucket_info = s3_connector.get_bucket_size()
        if bucket_info:
            print(f"Bucket: {bucket_info['bucket_name']}")
            print(f"Total size: {bucket_info['total_size_mb']} MB")
            print(f"Object count: {bucket_info['object_count']}")
            
    except Exception as e:
        print(f"Error: {e}")