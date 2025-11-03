from google.cloud import storage
from pathlib import Path
import logging
import os

logger = logging.getLogger(__name__)

def download_faiss_files_from_gcs():
    """
    Baixa arquivos FAISS do Google Cloud Storage no startup
    """
    bucket_name = os.getenv("GCS_BUCKET_NAME")
    
    if not bucket_name:
        logger.warning("GCS_BUCKET_NAME não configurado. Usando arquivos locais.")
        return
    
    try:
        client = storage.Client()
        bucket = client.bucket(bucket_name)
        
        # Arquivos para baixar
        files = [
            "index.faiss",
            "index.pkl"
        ]
        
        local_dir = Path("/app/data/faiss_index")
        local_dir.mkdir(parents=True, exist_ok=True)
        
        for filename in files:
            blob = bucket.blob(f"faiss_index/{filename}")
            local_path = local_dir / filename
            
            logger.info(f"Downloading {filename} from GCS...")
            blob.download_to_filename(str(local_path))
            logger.info(f"Downloaded {filename} ({local_path.stat().st_size / 1024 / 1024:.2f} MB)")
        
        logger.info("All FAISS files downloaded successfully")
        
    except Exception as e:
        logger.error(f"Failed to download FAISS files from GCS: {e}")
        raise