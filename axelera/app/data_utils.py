# Copyright Axelera AI, 2024
"""Dataset management for axelera.app.

Dataset configuration loading, status checking, downloading and verification,
plus the calibration data loaders. Self-contained: no dependency on axelera.zoo.
"""
from __future__ import annotations

import datetime
import enum
import json
from pathlib import Path
from typing import TYPE_CHECKING, Tuple, Union
from urllib.parse import urlparse
import zipfile

import numpy as np

from axelera import types

from . import logging_utils, utils
from .config import env
from .torch_utils import torch

if TYPE_CHECKING:
    from PIL import Image

LOG = logging_utils.getLogger(__name__)


class DatasetYamlFile(enum.Enum):
    DATASET_PRIVATE = 'dataset_private.yaml'
    DATASET_PROMPT = 'dataset_prompt.yaml'
    DATASET_PUBLIC = 'dataset_public.yaml'


class DatasetConfig:
    def __init__(self, yaml_path: str | Path, dataset_yaml_name: DatasetYamlFile):
        self.config = self._load_yaml(yaml_path)
        self._validate_config(dataset_yaml_name)

    def _load_yaml(self, yaml_path: str | Path) -> dict:
        import yaml

        with open(yaml_path) as file:
            return yaml.safe_load(file)

    def _validate_config(self, dataset_yaml_name: DatasetYamlFile):
        for dataset, data in self.config.items():
            assert 'description' in data, f"Missing 'description' for {dataset}"
            if dataset_yaml_name != DatasetYamlFile.DATASET_PUBLIC:
                assert 'download_hint' in data, f"Missing 'download_hint' for {dataset}"
            if dataset_yaml_name != DatasetYamlFile.DATASET_PROMPT:
                assert 'splits' in data, f"Missing 'splits' for {dataset}"

                for split, split_data in data['splits'].items():
                    for item in split_data:
                        # An entry names an archive (`url`), a hub repository (`hub`), or
                        # neither. Neither is how a set nobody mirrors is declared: the
                        # dataset's `download_hint` is then the whole entry and `check_files`
                        # is what verifies whatever the user placed. It is also the shape a
                        # redacted entry takes, which is why the prompt table is exempt above.
                        if 'url' in item:
                            if not item['url'].startswith(('http://', 'https://', 's3://')):
                                raise ValueError(
                                    f"Invalid URL '{item['url']}' in {dataset}.{split}. "
                                    "Must start with 'https://' or 's3://'."
                                )
                            assert 'drop_dirs' in item, f"Missing 'drop_dirs' in {dataset}.{split}"
                            if 'md5' in item:
                                assert isinstance(
                                    item['md5'], str
                                ), f"Invalid md5 format in {dataset}.{split}"
                        elif 'hub' in item:
                            hub = item['hub']
                            assert isinstance(
                                hub, dict
                            ), f"'hub' must be a mapping in {dataset}.{split}"
                            for key in ('repo', 'revision'):
                                assert key in hub, f"Missing 'hub.{key}' in {dataset}.{split}"
                        else:
                            assert 'download_hint' in data, (
                                f"{dataset}.{split} names no 'url' and no 'hub', so it can "
                                f"only be obtained by the user; it must declare a "
                                f"'download_hint' saying how."
                            )

    def get_datasets(self) -> list[str]:
        return list(self.config.keys())

    def get_dataset_info(self, dataset: str) -> dict | None:
        if not (dataset_info := self.config.get(dataset)):
            err_msg = f"Dataset '{dataset}' not found in configuration. "
            err_msg += f"Did you mean one of these: {self.get_datasets()}?"
            raise ValueError(err_msg)
        return dataset_info

    def get_description(self, dataset: str) -> str | None:
        dataset_info = self.get_dataset_info(dataset)
        return dataset_info['description'] if dataset_info else None

    def get_split_files_str(self, dataset: str, split: str) -> str:
        files = self.get_files(dataset, split)
        if files:
            return ', '.join(f"'{item['name']}'" for item in files if 'name' in item)
        return ''

    def get_download_hint(self, dataset: str, split: str = 'val') -> str | None:
        dataset_info = self.get_dataset_info(dataset)
        if dataset_info and 'download_hint' in dataset_info:
            hint_template = dataset_info['download_hint']
            split_files = self.get_split_files_str(dataset, split)
            hint = hint_template.format(split_files=split_files)
            return hint.strip()
        return None

    def get_splits(self, dataset: str) -> list[str] | None:
        dataset_info = self.get_dataset_info(dataset)
        return list(dataset_info['splits'].keys()) if dataset_info else None

    def get_files(self, dataset: str, split: str) -> list[dict] | None:
        dataset_info = self.get_dataset_info(dataset)
        if dataset_info and split in dataset_info.get('splits', {}):
            file_infos = dataset_info['splits'][split]
            for file_info in file_infos:
                if 'file' in file_info:
                    file_name = file_info['file']
                elif 'url' in file_info:
                    file_name = file_info['url'].split('/')[-1]
                else:
                    check_files = file_info.get('check_files', [])
                    file_name = check_files[0] if check_files else 'dataset_file'
                file_info['name'] = file_name
            return file_infos
        return None

    def get_urls(self, dataset: str, split: str) -> list[dict] | None:
        dataset_info = self.get_dataset_info(dataset)
        if dataset_info and split in dataset_info.get('splits', {}):
            return dataset_info['splits'][split]
        return None

    def verify_required_files(self, dataset_root: Path, dataset: str, split: str) -> list[str]:
        """Verify the existence of required files and directories for a given dataset and split."""
        dataset_info = self.get_dataset_info(dataset)
        if dataset_info and split in dataset_info.get('splits', {}):
            split_data = dataset_info['splits'][split]
            missing_files = []
            for item in split_data:
                check_files = item.get('check_files', [])
                for file in check_files:
                    file_path = dataset_root / file
                    if not file_path.exists():
                        missing_files.append(str(file_path))
            return missing_files
        return []


class DatasetStatus(enum.Enum):
    COMPLETE = enum.auto()
    INCOMPLETE = enum.auto()
    CORRUPTED = enum.auto()
    NOT_FOUND = enum.auto()
    IGNORE_CHECK = enum.auto()


def _create_completion_stamp(
    dataset_root: Path, dataset_name: str, split: str, config: DatasetConfig
):
    complete_file = dataset_root / ".ax_dataset_complete"
    md5_checksums = {}
    files = config.get_files(dataset_name, split)
    for file_info in files:
        md5_checksums[file_info['name']] = file_info.get('md5', '')

    existing_data = {}
    if complete_file.exists():
        with open(complete_file) as f:
            existing_data = json.load(f)

    timestamp = datetime.datetime.now().isoformat()
    dataset_key = f"{dataset_name}_{split}"

    if dataset_key not in existing_data:
        existing_data[dataset_key] = {"history": []}

    update_entry = {"timestamp": timestamp, "md5_checksums": md5_checksums}

    existing_data[dataset_key]["history"].append(update_entry)
    existing_data[dataset_key]["last_updated"] = timestamp

    with open(complete_file, 'w') as f:
        json.dump(existing_data, f, indent=2)


def _check_dataset_status(
    dataset_root: Path,
    dataset_name: str,
    split: str,
    config: DatasetConfig,
    is_private: bool,  # noqa: ARG001 -- kept for API compatibility
    s3_available: str = '0',
) -> tuple[DatasetStatus, str]:
    if not dataset_root.exists():
        return DatasetStatus.NOT_FOUND, f"Dataset directory {dataset_root} does not exist."

    # ImageNet and Customer.* datasets bypass stamp validation entirely:
    # - ImageNet: torchvision handles extraction of manually placed tar files,
    #   so our stamp/download system doesn't apply.
    # - Customer.*: custom datasets prepared by the customer, not managed by us.
    # All other private datasets use the stamp system (manual download + verify + stamp
    # in customer environments, auto-download + stamp in internal environments).
    if dataset_name == 'ImageNet' and s3_available == '0':
        return DatasetStatus.IGNORE_CHECK, "Ignore the check for ImageNet in customer environment."
    elif dataset_name.startswith('Customer.'):
        return DatasetStatus.IGNORE_CHECK, "Ignore the check for Customer dataset."

    complete_file = dataset_root / ".ax_dataset_complete"
    if complete_file.exists():
        with open(complete_file) as f:
            stored_data = json.load(f)

        dataset_key = f"{dataset_name}_{split}"
        dataset_info = stored_data.get(dataset_key)
        if not dataset_info:
            return DatasetStatus.INCOMPLETE, f"No completion data found for {dataset_key}."

        history = dataset_info.get("history", [])
        if not history:
            return DatasetStatus.INCOMPLETE, f"No history found for {dataset_key}."

        latest_entry = history[-1]
        stored_md5s = latest_entry.get("md5_checksums", {})
        last_updated = dataset_info.get("last_updated", "Unknown")

        files = config.get_files(dataset_name, split)
        for file_info in files:
            config_md5 = file_info.get('md5')
            stored_md5 = stored_md5s.get(file_info['name'])

            if config_md5 and stored_md5 and config_md5 != stored_md5:
                return (
                    DatasetStatus.CORRUPTED,
                    f"MD5 mismatch for {file_info['name']}. "
                    "File may have been modified or config updated.",
                )

        update_count = len(history)
        return (
            DatasetStatus.COMPLETE,
            f"All files present and MD5 checksums match the configuration. "
            f"Last updated: {last_updated}. Total updates: {update_count}",
        )

    contains = [p.name for p in dataset_root.iterdir() if p.name not in ('.DS_Store', '__MACOSX')]
    if not contains:
        return DatasetStatus.INCOMPLETE, "Dataset directory is empty."
    else:
        return (
            DatasetStatus.INCOMPLETE,
            f"Dataset directory contains: {', '.join(contains)}. No completion stamp found.",
        )


def _download_dataset(dataset_dir: Path, dataset_name: str, split: str, config: DatasetConfig):
    files = config.get_files(dataset_name, split)
    if not files:
        raise ValueError(f"No files found for dataset '{dataset_name}' split '{split}'.")

    dataset_dir.mkdir(parents=True, exist_ok=True)

    for file_info in files:
        url = file_info['url']
        drop_dirs = file_info['drop_dirs']
        md5 = file_info.get('md5', '')
        sub_dir = file_info.get('sub_dir', '')
        target_dir = dataset_dir / sub_dir if sub_dir else dataset_dir
        file_path = target_dir / file_info['name']
        if dataset_name == 'ImageNet':
            # special case for ImageNet, as we let torchvision do the organization
            utils.download(url, file_path, md5)
            if split == 'subset' and file_info['name'] == 'imagenet_subset.zip':
                utils.extract(file_path, drop_dirs=drop_dirs)
                file_path.unlink()
        else:
            utils.download_and_extract_asset(
                url, file_path, md5, drop_dirs=drop_dirs, delete_archive=True
            )


def _is_dataset_dir_empty(dataset_root: Path) -> bool:
    if not dataset_root.exists():
        return True
    contents = [p for p in dataset_root.iterdir() if p.name not in ('.DS_Store', '__MACOSX')]
    return len(contents) == 0


def _print_hint(message: str):
    try:
        from rich.console import Console
        from rich.rule import Rule
    except ImportError:
        print(f"HINT: {message}")
        return

    console = Console()
    # Use horizontal rules instead of a box panel so that shell commands
    # in the hint text are easy to copy-paste without border characters.
    console.print(Rule("HINT", style="bold red"))
    console.print(message.strip())
    console.print(Rule(style="red"))


def _check_and_download_dataset(
    dataset_name: str,
    data_root_dir: Path,
    split: str = 'val',
    is_private: bool = True,
    *,
    framework_dir: Path | None = None,
    s3_available: str = '0',
):
    """Check dataset status and download if needed.

    Args:
        dataset_name: Name of the dataset.
        data_root_dir: Root directory for dataset storage.
        split: Dataset split (default: 'val').
        is_private: Whether this is a private (licensed) dataset.
        framework_dir: Path to framework root (for locating dataset YAML configs).
            Required when using YAML-based dataset configs.
        s3_available: S3 availability flag ('0'=no, '1'=yes, 'subset'=CI mode).

    """
    dataset_yaml_name = (
        DatasetYamlFile.DATASET_PRIVATE if is_private else DatasetYamlFile.DATASET_PUBLIC
    )

    if framework_dir is None:
        raise ValueError(
            "framework_dir is required for YAML-based dataset config resolution. "
            "Pass the framework root directory."
        )

    url_config = framework_dir / f'ax_datasets/{dataset_yaml_name.value}'
    if not url_config.exists():
        if is_private:
            prompt = framework_dir / f'ax_datasets/{DatasetYamlFile.DATASET_PROMPT.value}'
            if 'Customer.' in dataset_name:
                LOG.warning(
                    f"Dataset '{dataset_name}' is a customer dataset. "
                    "Please prepare your own dataset yaml file."
                )
                return
            elif prompt.exists():
                url_config = prompt
                dataset_yaml_name = DatasetYamlFile.DATASET_PROMPT
                LOG.debug(f"Using {DatasetYamlFile.DATASET_PROMPT.value}")
            else:
                raise FileNotFoundError(
                    f"Neither {dataset_yaml_name.value} nor "
                    f"{DatasetYamlFile.DATASET_PROMPT.value} found in {url_config.parent}"
                )
        else:
            raise FileNotFoundError(f"{dataset_yaml_name.value} not found in {url_config.parent}")

    config = DatasetConfig(url_config, dataset_yaml_name)
    dataset_info = config.get_dataset_info(dataset_name)

    if s3_available.lower() == 'subset' and 'subset' in dataset_info.get('splits', {}):
        split = 'subset'

    dataset_status, status_message = _check_dataset_status(
        data_root_dir, dataset_name, split, config, is_private, s3_available
    )

    if dataset_status == DatasetStatus.COMPLETE:
        missing_files = config.verify_required_files(data_root_dir, dataset_name, split)
        if missing_files:
            LOG.error(
                f"Dataset '{dataset_name}' is complete but has missing files: "
                f"{', '.join(missing_files)}. Try to download the dataset again."
            )
            dataset_status = DatasetStatus.INCOMPLETE
        else:
            LOG.debug(
                f"Dataset '{dataset_name}' is already complete and verified. Skipping download."
            )
            return
    else:
        LOG.debug(f"Dataset '{dataset_name}' status: {dataset_status.value}\n{status_message}")

    downloaded = False
    if dataset_status in [DatasetStatus.INCOMPLETE, DatasetStatus.NOT_FOUND]:
        if s3_available == '0' and is_private:
            # Customer environment: cannot auto-download private datasets.
            # If the user already manually placed files, verify and stamp them.
            if dataset_status == DatasetStatus.NOT_FOUND or _is_dataset_dir_empty(data_root_dir):
                hint = config.get_download_hint(dataset_name, split)
                full_message = f"{status_message}\n\n{hint}"
                _print_hint(full_message)
                raise RuntimeError("Please follow the hint to download the dataset.")
            missing = config.verify_required_files(data_root_dir, dataset_name, split)
            if missing:
                hint = config.get_download_hint(dataset_name, split)
                full_message = (
                    f"{status_message}\n\n"
                    f"Missing required files:\n"
                    + "\n".join(f"  - {f}" for f in missing)
                    + f"\n\n{hint}"
                )
                _print_hint(full_message)
                raise RuntimeError("Please follow the hint to download the dataset.")
            LOG.info(
                f"Dataset '{dataset_name}' appears to have been manually downloaded. "
                f"Creating completion stamp."
            )
        else:
            _download_dataset(data_root_dir, dataset_name, split, config)
            downloaded = True
    elif dataset_status == DatasetStatus.CORRUPTED:
        LOG.warning(f"Dataset '{dataset_name}' appears to be corrupted. Redownloading...")
        _download_dataset(data_root_dir, dataset_name, split, config)
        downloaded = True

    _create_completion_stamp(data_root_dir, dataset_name, split, config)
    if downloaded:
        LOG.info(
            f"Dataset '{dataset_name}' split '{split}' downloaded successfully to {data_root_dir}"
        )


def check_dataset_directory(dataset_root: Path) -> tuple[bool, str]:
    """Check if the dataset directory exists and is a valid dataset directory."""
    text = []
    text.append(f'\n        Note: {dataset_root} :')

    if dataset_root.is_symlink():
        resolved_path = dataset_root.resolve()
        broken = 'broken ' if not resolved_path.exists() else ''
        text.append(f"\tis a {broken}symlink to {resolved_path}")
        dataset_root = resolved_path

    if not dataset_root.exists():
        text.append("\tdoes not exist")
        return False, '\n'.join(text)

    if not dataset_root.is_dir():
        text.append("\tis not a directory")
        return False, '\n'.join(text)
    else:
        if not any(dataset_root.iterdir()):
            text.append("\tis an empty directory")
            return False, '\n'.join(text)
    return True, '\n'.join(text)


def _determine_drop_dirs(zip_file: Path) -> int | None:
    with zipfile.ZipFile(zip_file, 'r') as zip_ref:
        file_list = zip_ref.namelist()

        if all('/' not in file for file in file_list):
            return 0

        top_level_dirs = {file.split('/')[0] for file in file_list if '/' in file}
        if len(top_level_dirs) == 1 and all(file.count('/') <= 1 for file in file_list):
            return 1

        return None


def download_repr_dataset(
    repr_imgs_path: Path, repr_imgs_url: str, repr_imgs_md5: str = ''
) -> bool:
    """Download and extract a representative dataset for calibration.

    Return True if downloaded and extracted, False if already present.
    """
    url_filename = urlparse(repr_imgs_url).path.split('/')[-1]
    target_file = repr_imgs_path / url_filename

    if not repr_imgs_path.is_dir() or not any(
        file for file in repr_imgs_path.iterdir() if file != target_file
    ):
        repr_imgs_path.mkdir(parents=True, exist_ok=True)
        utils.download(repr_imgs_url, target_file, repr_imgs_md5)
        if target_file.suffix == '.zip':
            drop_dirs = _determine_drop_dirs(target_file)
        else:
            raise ValueError(f"Unsupported file type: {target_file}")

        if drop_dirs is None:
            LOG.warning(
                f"Unable to determine the correct directory structure. "
                f"Please manually organize the representative dataset in {repr_imgs_path}"
            )
        else:
            utils.extract(target_file, drop_dirs=drop_dirs)
        LOG.debug(f"{url_filename} uncompressed. Delete the archive file")
        target_file.unlink()
        return True
    return False


# Historical name kept for app/llm dataset-download callbacks.
download_repr_dataset_impl = download_repr_dataset


class NormalizedDataIterator:
    def __init__(self, user_dataloader, formatter, process_batch):
        self._user_dataloader = user_dataloader
        self._process_batch = process_batch or (lambda x: x)
        self._validated = None if process_batch else True
        self._formatter = formatter
        self._iter_dataloader = iter(user_dataloader)

    def __iter__(self):
        return self

    def __next__(self):
        batch_data = next(self._iter_dataloader)
        axelera_batch_data = self._formatter(batch_data)
        axelera_batch_data = self._process_batch(axelera_batch_data)
        if not self._validated:
            if self._validated is None:
                self._validated = False
                self._first = axelera_batch_data
            else:
                self._validated = True
                if _same_batch(self._first, axelera_batch_data):
                    LOG.warning(
                        "The first two calibration batches are identical. The calibration dataset "
                        "probably contains duplicate images, or the dataloader returns the same data "
                        "every time. Quantization continues, but duplicates add no calibration "
                        "information: remove them from the calibration dataset."
                    )
        return axelera_batch_data


def _same_batch(lhs, rhs) -> bool:
    if isinstance(lhs, (tuple, list)):
        return len(lhs) == len(rhs) and all(np.array_equal(a, b) for a, b in zip(lhs, rhs))
    return np.array_equal(lhs, rhs)


class NormalizedDataLoaderImpl(types.NormalizedDataLoader):
    def __init__(self, user_dataloader, formatter, is_calibration, num_batches=100):
        self.user_dataloader = utils.LimitedLengthDataLoader(user_dataloader, num_batches)
        self.formatter = formatter
        self.is_calibration = is_calibration
        # preprocess onnxruntime session built from build_preprocess_ort()
        self.pp_ort_session = None
        self._validated = None

    @staticmethod
    def required_batches(num_images, batch_size):
        return (num_images + batch_size - 1) // batch_size

    def __iter__(self):
        return NormalizedDataIterator(
            self.user_dataloader,
            self.formatter,
            self._process_batch if self.is_calibration else None,
        )

    def __len__(self):
        return len(self.user_dataloader)

    def _process_batch(self, image_data):
        if self.pp_ort_session:
            return self.preprocess(image_data)

        return image_data

    def preprocess(self, image_batch):
        all_outputs = [[] for _ in range(len(self.pp_output_names))]

        for image in image_batch:
            image_4d = image.unsqueeze(0).numpy()  # The shape becomes (1, C, H, W)
            results = self.pp_ort_session.run(
                self.pp_output_names, {self.pp_input_names[0]: image_4d}
            )

            for i, output in enumerate(results):
                torch_tensor = torch.tensor(output).squeeze(0)
                all_outputs[i].append(torch_tensor)

        batched_outputs = [torch.stack(output_list, dim=0) for output_list in all_outputs]
        return batched_outputs[0] if len(batched_outputs) == 1 else tuple(batched_outputs)

    def build_preprocess_ort(self, preprocess_graph):
        # this function is called by axelera-compiler before passing into quantizer
        import onnxruntime

        self.pp_ort_session = onnxruntime.InferenceSession(
            preprocess_graph, providers=['CPUExecutionProvider']
        )
        self.pp_input_names = [node.name for node in self.pp_ort_session.get_inputs()]
        self.pp_output_names = [node.name for node in self.pp_ort_session.get_outputs()]


def check_and_download_dataset(
    dataset_name: str, data_root_dir: Path, split: str = 'val', is_private: bool = True
):
    """Check dataset status and download if needed.

    Injects ``framework_dir`` and ``s3_available`` from the app environment and
    delegates to the dataset-core ``_check_and_download_dataset``.
    """
    return _check_and_download_dataset(
        dataset_name,
        data_root_dir,
        split,
        is_private,
        framework_dir=env.framework,
        s3_available=env.s3_available,
    )


def get_image_size(image: Union[np.ndarray, Image.Image]) -> Tuple[int, int]:
    """Get the image size in (height, width) format."""
    if isinstance(image, np.ndarray):
        return image.shape[:2]
    else:
        return image.size[::-1]


def download_custom_dataset(data_root, **kwargs):
    if 'dataset_url' in kwargs:
        utils.download_and_extract_asset(
            kwargs['dataset_url'],
            data_root / kwargs['dataset_url'].split('/')[-1],
            md5=kwargs.get('dataset_md5', None),
            drop_dirs=kwargs.get('dataset_drop_dirs', 0),
        )
