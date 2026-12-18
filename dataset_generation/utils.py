import logging
from hashlib import md5
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image

from . import LOGGING_LEVEL
from .data import MD5_HASH, IMAGE_FIELD

logger = logging.getLogger(__name__)
logger.setLevel(LOGGING_LEVEL)


def get_pixel_md5(image_field: str) -> str:
    with open(image_field, 'rb') as f:
        with Image.open(f) as img:
            img_standardized = img.convert('RGB')
            pixel_bytes = img_standardized.tobytes()
            return md5(pixel_bytes).hexdigest()


def save_yaml_file(data: dict, output_dir: Path, name: str):
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir/name).open('w') as f:
        yaml.dump(data, f)


def drop_identical_images(data: pd.DataFrame) -> pd.DataFrame:
    """
    Uses the MD5 hash of the image to remove duplicates, reusing existing
    hashes in `data[MD5_HASH]` and `.cache/hashes.csv` before computing new ones.
    """
    cache_path = Path('.cache/hashes.csv')
    data = data.copy()

    # Ensure MD5_HASH column exists and treat empty/whitespace strings as missing
    if MD5_HASH not in data.columns:
        data[MD5_HASH] = pd.NA
    else:
        data[MD5_HASH] = data[MD5_HASH].replace(r'^\s*$', pd.NA, regex=True)

    # 1. Load existing cache if present
    if cache_path.is_file():
        logger.info('Loading hashes from cache')
        cache_df = (
            pd.read_csv(cache_path, dtype={IMAGE_FIELD: 'string', MD5_HASH: 'string'})
            .dropna(subset=[IMAGE_FIELD, MD5_HASH])
            .drop_duplicates(subset=[IMAGE_FIELD], keep='last')
        )
        cache_map = cache_df.set_index(IMAGE_FIELD)[MD5_HASH]
    else:
        cache_df = pd.DataFrame(columns=[IMAGE_FIELD, MD5_HASH])
        cache_map = pd.Series(dtype='string')

    # 2. Fill only missing hashes from cache (preserves hashes already in `data`)
    data[MD5_HASH] = data[MD5_HASH].fillna(data[IMAGE_FIELD].map(cache_map))

    # 3. Compute hashes only for rows still missing an MD5
    missing_mask = data[MD5_HASH].isna() | (data[MD5_HASH].astype(str).str.strip() == '')
    num_to_check = int(missing_mask.sum())

    if num_to_check > 0:
        logger.info(f'Calculating hashes for {num_to_check} new images')
        data.loc[missing_mask, MD5_HASH] = (
            data.loc[missing_mask, IMAGE_FIELD].apply(get_pixel_md5)
        )

        # 4. Update persistent cache
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        new_hashes = data.loc[missing_mask, [IMAGE_FIELD, MD5_HASH]].dropna(subset=[IMAGE_FIELD, MD5_HASH])
        updated_cache = (
            pd.concat([cache_df, new_hashes], ignore_index=True)
            .drop_duplicates(subset=[IMAGE_FIELD], keep='last')
        )
        updated_cache.to_csv(cache_path, index=False)

    # 5. Drop duplicates based on MD5 hash
    num_starting = len(data)
    output = data.drop_duplicates(subset=[MD5_HASH])

    logger.info(f'Dropped {num_starting - len(output)} duplicated images')
    return output


def is_image_corrupted(image_path):
    try:
        img = Image.open(image_path)
        img.verify()  # Verify the image structure
        return False  # Image is not corrupted
    except (IOError, SyntaxError) as e:
        logger.error(e)
        return True  # Image is corrupted
