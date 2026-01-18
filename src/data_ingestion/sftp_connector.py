"""
SFTP Connector for Credit Card Transaction Data
Handles secure file transfer from SFTP servers to local storage or AWS S3.
"""

import os
import glob
import logging
from datetime import datetime, timedelta
from typing import List, Optional, Dict, Any
import paramiko
import pysftp
from pathlib import Path
import yaml

class SFTPConnector:
    """
    Handles SFTP connections and file transfers for credit card transaction data.
    """
    
    def __init__(self, config_path: str = "config/data_config.yaml"):
        """
        Initialize SFTP connector with configuration.
        
        Args:
            config_path: Path to configuration file
        """
        self.logger = logging.getLogger(__name__)
        self.config = self._load_config(config_path)
        self.sftp_config = self.config.get('sftp', {})
        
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
    
    def connect(self) -> pysftp.Connection:
        """
        Establish SFTP connection.
        
        Returns:
            SFTP connection object
        """
        try:
            cnopts = pysftp.CnOpts()
            cnopts.hostkeys = None  # Disable host key checking for demo
            
            connection = pysftp.Connection(
                host=self.sftp_config['host'],
                port=self.sftp_config.get('port', 22),
                username=self.sftp_config['username'],
                private_key=self.sftp_config.get('private_key_path'),
                cnopts=cnopts
            )
            
            self.logger.info(f"Successfully connected to SFTP server: {self.sftp_config['host']}")
            return connection
            
        except Exception as e:
            self.logger.error(f"Failed to connect to SFTP server: {e}")
            raise
    
    def list_files(self, connection: pysftp.Connection, 
                   date_range: Optional[tuple] = None) -> List[str]:
        """
        List available files on SFTP server.
        
        Args:
            connection: SFTP connection object
            date_range: Optional tuple of (start_date, end_date) for filtering
            
        Returns:
            List of file names matching the pattern
        """
        try:
            remote_dir = self.sftp_config.get('remote_directory', '/')
            file_pattern = self.sftp_config.get('file_pattern', '*.csv')
            
            connection.chdir(remote_dir)
            all_files = connection.listdir()
            
            # Filter files by pattern
            matching_files = [f for f in all_files if self._matches_pattern(f, file_pattern)]
            
            # Filter by date range if provided
            if date_range:
                matching_files = self._filter_files_by_date(matching_files, date_range)
            
            self.logger.info(f"Found {len(matching_files)} files matching pattern")
            return matching_files
            
        except Exception as e:
            self.logger.error(f"Failed to list files: {e}")
            raise
    
    def download_files(self, connection: pysftp.Connection, 
                      file_names: List[str], 
                      local_directory: str) -> List[str]:
        """
        Download files from SFTP server to local directory.
        
        Args:
            connection: SFTP connection object
            file_names: List of file names to download
            local_directory: Local directory to save files
            
        Returns:
            List of local file paths
        """
        try:
            # Create local directory if it doesn't exist
            Path(local_directory).mkdir(parents=True, exist_ok=True)
            
            downloaded_files = []
            remote_dir = self.sftp_config.get('remote_directory', '/')
            
            for file_name in file_names:
                remote_path = f"{remote_dir.rstrip('/')}/{file_name}"
                local_path = os.path.join(local_directory, file_name)
                
                try:
                    connection.get(remote_path, local_path)
                    downloaded_files.append(local_path)
                    self.logger.info(f"Downloaded: {file_name}")
                    
                except Exception as e:
                    self.logger.error(f"Failed to download {file_name}: {e}")
                    continue
            
            self.logger.info(f"Successfully downloaded {len(downloaded_files)} files")
            return downloaded_files
            
        except Exception as e:
            self.logger.error(f"Failed to download files: {e}")
            raise
    
    def download_latest_files(self, local_directory: str, 
                             days_back: int = 7) -> List[str]:
        """
        Download latest files from SFTP server.
        
        Args:
            local_directory: Local directory to save files
            days_back: Number of days to look back for files
            
        Returns:
            List of local file paths
        """
        try:
            with self.connect() as sftp:
                end_date = datetime.now()
                start_date = end_date - timedelta(days=days_back)
                
                available_files = self.list_files(sftp, (start_date, end_date))
                
                if not available_files:
                    self.logger.warning("No files found in the specified date range")
                    return []
                
                downloaded_files = self.download_files(sftp, available_files, local_directory)
                return downloaded_files
                
        except Exception as e:
            self.logger.error(f"Failed to download latest files: {e}")
            raise
    
    def _matches_pattern(self, filename: str, pattern: str) -> bool:
        """
        Check if filename matches the given pattern.
        
        Args:
            filename: File name to check
            pattern: Pattern to match against
            
        Returns:
            True if filename matches pattern
        """
        import fnmatch
        return fnmatch.fnmatch(filename, pattern)
    
    def _filter_files_by_date(self, file_names: List[str], 
                             date_range: tuple) -> List[str]:
        """
        Filter files by date range based on filename.
        
        Args:
            file_names: List of file names
            date_range: Tuple of (start_date, end_date)
            
        Returns:
            Filtered list of file names
        """
        filtered_files = []
        start_date, end_date = date_range
        
        for file_name in file_names:
            try:
                # Extract date from filename (assuming format: transactions_YYYYMMDD.csv)
                date_str = file_name.split('_')[1].split('.')[0]
                file_date = datetime.strptime(date_str, '%Y%m%d')
                
                if start_date <= file_date <= end_date:
                    filtered_files.append(file_name)
                    
            except (IndexError, ValueError):
                self.logger.warning(f"Could not extract date from filename: {file_name}")
                continue
        
        return filtered_files
    
    def cleanup_local_files(self, local_directory: str, 
                           keep_days: int = 30) -> None:
        """
        Clean up old local files.
        
        Args:
            local_directory: Directory to clean up
            keep_days: Number of days to keep files
        """
        try:
            cutoff_date = datetime.now() - timedelta(days=keep_days)
            
            for file_path in glob.glob(os.path.join(local_directory, "*")):
                file_date = datetime.fromtimestamp(os.path.getmtime(file_path))
                
                if file_date < cutoff_date:
                    os.remove(file_path)
                    self.logger.info(f"Removed old file: {file_path}")
                    
        except Exception as e:
            self.logger.error(f"Failed to cleanup local files: {e}")
    
    def get_file_info(self, connection: pysftp.Connection, 
                     file_name: str) -> Dict[str, Any]:
        """
        Get file information from SFTP server.
        
        Args:
            connection: SFTP connection object
            file_name: Name of the file
            
        Returns:
            Dictionary with file information
        """
        try:
            remote_dir = self.sftp_config.get('remote_directory', '/')
            remote_path = f"{remote_dir.rstrip('/')}/{file_name}"
            
            file_attrs = connection.stat(remote_path)
            
            return {
                'file_name': file_name,
                'size_bytes': file_attrs.st_size,
                'modified_time': datetime.fromtimestamp(file_attrs.st_mtime),
                'permissions': oct(file_attrs.st_mode)[-3:],
                'remote_path': remote_path
            }
            
        except Exception as e:
            self.logger.error(f"Failed to get file info for {file_name}: {e}")
            raise


# Example usage and testing functions
if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Example usage
    sftp_connector = SFTPConnector()
    
    try:
        # Download latest files
        local_files = sftp_connector.download_latest_files(
            local_directory="data/raw",
            days_back=7
        )
        
        print(f"Downloaded {len(local_files)} files:")
        for file_path in local_files:
            print(f"  - {file_path}")
            
    except Exception as e:
        print(f"Error: {e}")