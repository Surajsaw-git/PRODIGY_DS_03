import os
import logging
import zipfile
import requests
import io

# Setup logging
log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'logs')
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, 'data_loading.log')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file, encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# UCI Bank Marketing dataset URL
DATASET_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00222/bank.zip"

def download_and_extract_bank_data(data_dir):
    """
    Downloads the Bank Marketing zip file from UCI and extracts bank.csv.
    """
    logger.info("Initializing Bank Marketing dataset download...")
    try:
        os.makedirs(data_dir, exist_ok=True)
        target_csv_path = os.path.join(data_dir, 'bank.csv')
        
        logger.info(f"Sending request to: {DATASET_URL}")
        response = requests.get(DATASET_URL, timeout=30)
        response.raise_for_status()
        
        logger.info("Download complete. Extracting zip file contents in memory...")
        with zipfile.ZipFile(io.BytesIO(response.content)) as zip_ref:
            # We want 'bank.csv' (which is the smaller 4521-row version of the dataset, ideal for light operations)
            file_names = zip_ref.namelist()
            logger.info(f"Files found in zip: {file_names}")
            
            if 'bank.csv' in file_names:
                # Extract bank.csv
                logger.info("Extracting 'bank.csv' to data directory...")
                zip_ref.extract('bank.csv', data_dir)
                logger.info(f"Successfully extracted 'bank.csv' to {target_csv_path}")
            else:
                raise FileNotFoundError("bank.csv was not found inside the downloaded zip archive.")
                
        # Quick validation
        if os.path.exists(target_csv_path):
            file_size = os.path.getsize(target_csv_path)
            logger.info(f"Verification: Extracted bank.csv exists. Size: {file_size} bytes.")
        else:
            raise FileNotFoundError("Extracted bank.csv was not created.")
            
    except requests.exceptions.RequestException as req_err:
        logger.error(f"Network error during download: {req_err}", exc_info=True)
        raise
    except Exception as e:
        logger.error(f"Failed during download or extraction process: {e}", exc_info=True)
        raise

def main():
    try:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        data_dir = os.path.join(base_dir, '..', 'data')
        download_and_extract_bank_data(data_dir)
    except Exception as e:
        logger.error(f"Critical execution error in load_data.py main: {e}", exc_info=True)
        exit(1)

if __name__ == "__main__":
    main()
