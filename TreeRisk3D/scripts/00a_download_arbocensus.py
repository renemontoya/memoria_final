import argparse
import os
from pathlib import Path

from google.cloud import storage


DOWNLOAD_DIRS = [
    "20250307_3",
    "20250307_4",
    "20250307_7",
    "20250307_8",
    "20250307_9",
    "20250307_5",
    "20250307_6",
    "20250307_12",
    "20250307_13",
    "20250307_16",
    "20250307_17",
    "20250307_18",
    "20250307_14",
    "20250307_15",
    "20250307_19",
    "20250307_20",
    "20250307_21",
    "20250307_22",
    "20250307_23",
    "20250307_24",
    "20250307_25",
    "20250307_26",
]

BUCKET_NAME = "arbocensus-330912.appspot.com"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DESTINATION = PROJECT_ROOT / "data" / "raw" / "dataset_descargado"


def download_blob_prefix(bucket_name, prefix, destination_folder):
    client = storage.Client.create_anonymous_client()
    bucket = client.bucket(bucket_name)
    blobs = bucket.list_blobs(prefix=prefix)

    downloaded_files = 0
    for blob in blobs:
        local_path = os.path.join(str(destination_folder), blob.name)
        os.makedirs(os.path.dirname(local_path), exist_ok=True)

        if blob.name.endswith("/"):
            continue
        if os.path.exists(local_path):
            continue

        print(f"Descargando: {blob.name} -> {local_path}")
        blob.download_to_filename(local_path)
        downloaded_files += 1
    return downloaded_files


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefixes", nargs="+", default=DOWNLOAD_DIRS)
    ap.add_argument("--destination_folder", default=str(DEFAULT_DESTINATION))
    args = ap.parse_args()

    destination_folder = Path(args.destination_folder).resolve()
    destination_folder.mkdir(parents=True, exist_ok=True)

    print("Iniciando descarga del dataset Arbocensus...")
    for prefix in args.prefixes:
        try:
            print(f"\n--- Procesando: {prefix} ---")
            count = download_blob_prefix(BUCKET_NAME, prefix, destination_folder)
            print(f"Completado {prefix}: {count} archivos descargados.")
        except Exception as e:
            print(f"Hubo un error con {prefix}: {e}")

    print(f"\nDescarga finalizada en {destination_folder}")
