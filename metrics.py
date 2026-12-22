import csv
import logging
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from torchmetrics import MetricCollection
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassPrecision,
    MulticlassRecall,
    MulticlassF1Score,
    MulticlassStatScores)
from yacs.config import CfgNode

from datetime import datetime

from dataset_generation.data import MORPHOS_NAME


def get_model_metrics(config: CfgNode) -> MetricCollection:
    num_classes = config.MODEL.NUM_CLASSES
    metrics = [
        MulticlassAccuracy(num_classes=num_classes, average="micro"),
        MulticlassPrecision(num_classes=num_classes, average="macro"),
        MulticlassRecall(num_classes=num_classes, average="macro"),
        MulticlassF1Score(num_classes=num_classes, average="macro"),
    ]
    if config.EVAL_MODE:
        metrics.append(MulticlassStatScores(num_classes=num_classes, average="none"))
    return MetricCollection(metrics)


def _safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    out = np.zeros(num.shape, dtype=np.float64)
    mask = den != 0
    out[mask] = num[mask] / den[mask]
    return out


def _get_stats_from_metrics(metrics: MetricCollection, total_column_name: str) -> dict:
    """
    Get per class statistics
    Args:
        metrics: torchmetrics collection, has to have a `StatScores` metric
        total_column_name: name of the field with the total evaluation sample count
    Returns:
        dict[str,numpy array]
    """
    if 'MulticlassStatScores' in metrics.keys():
        stats = metrics['MulticlassStatScores']
        tp, fp, tn, fn = stats.tp.cpu().numpy(), stats.fp.cpu().numpy(), stats.tn.cpu().numpy(), stats.fn.cpu().numpy()
        with np.errstate(divide='ignore', invalid='ignore'):
            return {
                'TP': tp,
                'FP': fp,
                'TN': tn,
                'FN': fn,
                'Precision': _safe_div(tp, (tp + fp)),
                'Recall': _safe_div(tp, (tp + fn)),
                'F1': 2 * _safe_div(tp, (2 * tp + fp + fn)),
                total_column_name: tp + fn
            }
    else:
        # return zeros if MulticlassStatScores not entered, and print keys in case not as expected
        print('MulticlassStatScores not in keys, check dictionary')
        print(metrics.keys())
        return {
            'TP': 0,
            'FP': 0,
            'TN': 0,
            'FN': 0,
            'Precision': 0,
            'Recall': 0,
            'F1': 0,
            total_column_name: 0
        }


def get_stats(
        metrics: MetricCollection,
        class_names: List[str],
        output: Path,
        version: str,
        save_csv: bool = True):
    """
    Get and save per class statistics
    Args:
        metrics: torchmetrics collection, has to have a `StatScores` metric
        class_names: List of class names
        output_dir: Output directory path
        save_csv: Whether to save as a csv file

    Returns: Statistics data frame
    """
    stats_data = _get_stats_from_metrics(metrics, 'Total_samples')
    stats = pd.DataFrame(data=stats_data, index=class_names).fillna(0)  # fill NaNs with 0 in case tp + fp = 0
    stats.index.name = MORPHOS_NAME

    if save_csv:
        stats['model_name'] = version
        stats_csv = 'stats.csv'
        stats.to_csv(output / stats_csv)
        dataset_report_path = output/'dataset_report.csv'

        if dataset_report_path.exists():
            dataset_report_df = pd.read_csv(dataset_report_path)
            dataset_report_df[MORPHOS_NAME] = dataset_report_df[MORPHOS_NAME].astype(str)
            logging.info("Length of dataset_report: %d, stats: %d", len(dataset_report_df), len(stats))
            prefix = "dataset_report_"
            dataset_report_df = dataset_report_df.add_prefix(prefix).set_index(prefix + MORPHOS_NAME)
            stats = stats.merge(dataset_report_df, how="left", left_index=True, right_index=True)
            stats.to_csv(output / f"{prefix}stats.csv")
        else:
            logging.warning("dataset_report.csv not found at %s; skipping merge.", dataset_report_path)
            stats.to_csv(output / "stats.csv")

    return stats


def log_metrics(logger: logging.Logger, metrics: MetricCollection, aggregation: str):
    """
    Simple function to log classification metrics at batch or epoch level
    Args:
        logger:
        metrics:
        aggregation:

    Returns:

    """
    metrics_string = ' | '.join(f'{m} = {v}' for m, v in metrics.items() if m not in ['MulticlassStatScores'])
    logger.info(f'{aggregation.title()} metrics:\n\t{metrics_string}')


def dump_summary(metrics: MetricCollection, config: CfgNode, dump: bool = False):
    """
    Dump summary metrics to a CSV file 'training_results.csv'
    """

    summary = {
        'name': config.TAG,
        'version': config.VERSION,
        'train_images': config.DATA.TRAIN_SAMPLES,
        'test_images': config.DATA.TEST_SAMPLES,
        'number_of_classes': config.MODEL.NUM_CLASSES,
        'accuracy': round(metrics['MulticlassAccuracy'].item(), 3),
        'precision': round(metrics['MulticlassPrecision'].item(), 3),
        'recall': round(metrics['MulticlassRecall'].item(), 3),
        'f1': round(metrics['MulticlassF1Score'].item(), 3),
        'date': datetime.now().strftime("%Y-%m-%d")
    }

    if dump:
        csv_file = Path(config.OUTPUT).parent/f'{config.VERSION}_training_results.csv'
        exists = csv_file.is_file()
        with open(csv_file, 'a') as f:
            writer = csv.writer(f)
            if not exists:
                writer.writerow(summary.keys())
            writer.writerow(summary.values())

    return summary
