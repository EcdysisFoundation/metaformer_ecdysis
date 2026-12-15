from hashlib import md5
from pathlib import Path

import pandas as pd
from PIL import Image

MEDIA_ROOT = Path('/pool1/srv/bugbox3/bugbox3/media')


def get_pixel_md5(image_path: str | Path) -> str:
    with Image.open(image_path) as img:
        img_standardized = img.convert('RGB')
        pixel_bytes = img_standardized.tobytes()
        return md5(pixel_bytes).hexdigest()


def get_my_path(image: str) -> str:
    return str(MEDIA_ROOT / image.lstrip('/'))


def run_images():
    img_df = pd.read_csv('gbif_training_selections.csv')
    img_df['image_path'] = img_df['image'].apply(get_my_path)
    img_df['md5_hash'] = img_df['image_path'].apply(get_pixel_md5)
    img_df.to_csv('gbif_training_selections_w_md5.csv', index=False)


def dedupe():
    img_df = pd.read_csv('gbif_training_selections_w_md5.csv')
    img_df = img_df.drop_duplicates(subset=["md5_hash"])
    img_df.to_csv('gbif_training_selections_w_md5_deduped.csv', index=False)


def rename_recs():
    img_df = pd.read_csv('gbif_training_selections_w_md5_deduped.csv')
    img_df['specimen__classification__name'] = img_df['gbif_canonical_name']
    img_df.to_csv('gbif_training_selections_w_md5_deduped.csv')


if __name__ == '__main__':
    # run_images()
    # dedupe()
    rename_recs()
