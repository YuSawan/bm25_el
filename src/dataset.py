from typing import Optional

from datasets import DatasetDict, load_dataset
from datasets.fingerprint import get_temporary_cache_files_directory


def read_dataset(
        train_file: Optional[str] = None,
        validation_file: Optional[str] = None,
        test_file: Optional[str] = None,
        cache_dir: Optional[str] = None
        ) -> DatasetDict:
    """
    DatasetReader is for processing
    Input:
        train_file: dataset path for training
        validation_file: dataset path for validation
        test_file: dataset path for test
    Output: DatasetDict
    """
    data_files = {}
    if train_file is not None:
        data_files["train"] = train_file
    if validation_file is not None:
        data_files["validation"] = validation_file
    if test_file is not None:
        data_files["test"] = test_file
    cache_dir = cache_dir or get_temporary_cache_files_directory()
    raw_datasets = load_dataset("json", data_files=data_files, cache_dir=cache_dir)

    return raw_datasets
