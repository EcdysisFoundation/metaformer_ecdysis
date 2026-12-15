import pandas as pd

MORPHOS_ID = 'specimen__classification_id'
MORPHOS_NAME = 'specimen__classification__name'
IMAGE_FIELD = 'image'
MD5_HASH = 'md5_hash'
DATASET_DIR = 'datasets'
MORPHOSPECIES_MAP = 'morphospecies_map.csv'
SPECIES_COL = 'specimen__classification__gbif_species'
GENUS_COL = 'specimen__classification__gbif_genus'

DF_COLS = [
    MORPHOS_NAME,
    MORPHOS_ID,
    'specimen_id',
    IMAGE_FIELD,
    MD5_HASH,
    SPECIES_COL,
    GENUS_COL
]


def get_reviewed_images_df():
    specimen_df = pd.read_csv('dataset_generation/training_selections.csv')
    return pd.DataFrame(specimen_df)[DF_COLS]


def get_supplemental_images_df():
    """
    Supplemental images to use if not enough in get_reviewed_images_df
    """
    extra_df = pd.read_csv('dataset_generation/gbif_training_selections_w_md5_deduped.csv')
    extra_df[MORPHOS_NAME] = extra_df['gbif_canonical_name']
    extra_df[MORPHOS_ID] = extra_df['morphos_id']
    return extra_df.reindex(columns=DF_COLS)


def get_dataset(minimum_images=20, max_imgs_perclass=200, use_supplemental=True):
    if max_imgs_perclass < minimum_images:
        raise ValueError(
            f"max_imgs_perclass ({max_imgs_perclass}) cannot be less than minimum_images ({minimum_images})."
        )
    images_df = get_reviewed_images_df()
    underrepresented_species_dfs = []
    final_chunks = []

    if use_supplemental:
        images_supplemental = get_supplemental_images_df()
        all_categories = sorted(
            set(images_df[MORPHOS_NAME].dropna().unique())
            | set(images_supplemental[MORPHOS_NAME].dropna().unique())
        )
    else:
        all_categories = sorted(images_df[MORPHOS_NAME].dropna().unique())

    for category in all_categories:
        existing_rows = images_df[images_df[MORPHOS_NAME] == category]
        needed = max_imgs_perclass - len(existing_rows)

        if needed > 0 and use_supplemental:
            available_pool = images_supplemental[images_supplemental[MORPHOS_NAME] == category]
            sampled_rows = available_pool.head(needed)
            combined_category_df = pd.concat([existing_rows, sampled_rows], ignore_index=True)
        else:
            combined_category_df = existing_rows.head(max_imgs_perclass)

        if len(combined_category_df) >= minimum_images:
            final_chunks.append(combined_category_df)
        else:
            species = (
                combined_category_df[SPECIES_COL]
                .replace(r"^\s*$", pd.NA, regex=True)
                .dropna()
                .unique()
            )
            if len(species) == 1:
                underrepresented_species_dfs.append(combined_category_df)

    final_df = pd.concat(final_chunks, ignore_index=True) if final_chunks else pd.DataFrame(columns=images_df.columns)
    species_df = pd.concat(underrepresented_species_dfs, ignore_index=True) if underrepresented_species_dfs else pd.DataFrame(columns=images_df.columns)

    genus_counts_in_final = (
        final_df[GENUS_COL]
        .replace(r"^\s*$", pd.NA, regex=True)
        .value_counts()
        .to_dict()
    )

    genus_counts_in_underrep = (
        species_df[GENUS_COL]
        .replace(r"^\s*$", pd.NA, regex=True)
        .value_counts()
        .to_dict()
    )

    species_df[MORPHOS_NAME] = species_df[GENUS_COL]
    genus_chunks = []
    for genus, count in genus_counts_in_underrep.items():
        filtered_df = species_df[species_df[GENUS_COL] == genus].copy()
        if genus in genus_counts_in_final:
            needed_to_fill = max_imgs_perclass - genus_counts_in_final[genus]
            if needed_to_fill > 0:
                genus_chunks.append(filtered_df.head(needed_to_fill))
        elif count >= minimum_images:
            genus_chunks.append(filtered_df.head(max_imgs_perclass))
    if genus_chunks:
        final_df = pd.concat([final_df, *genus_chunks], ignore_index=True)

    if not final_df.empty:
        valid_classes = final_df[MORPHOS_NAME].value_counts()
        valid_classes = valid_classes[valid_classes >= minimum_images].index
        final_df = final_df[final_df[MORPHOS_NAME].isin(valid_classes)].reset_index(drop=True)

    return final_df


def set_morphospecies_map_index(morphospecies_map):
    morphospecies_map[MORPHOS_ID] = morphospecies_map[MORPHOS_ID].astype('str')
    morphospecies_map.reset_index(drop=True)
    morphospecies_map = morphospecies_map.set_index(MORPHOS_ID)
    return morphospecies_map


def get_morphospecies_map(images_df):
    morphospecies_map = images_df[[MORPHOS_ID, MORPHOS_NAME]].drop_duplicates()
    return set_morphospecies_map_index(morphospecies_map)
