# Copyright Axelera AI, 2026
"""The YAML-path ImageNet reads a `<split>/<wnid>/<image>` tree with or without the devkit."""
from __future__ import annotations

from pathlib import Path

from PIL import Image
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from ax_datasets.torchvision import ImageNet

FRAMEWORK = Path(__file__).resolve().parent.parent
WNIDS = ['n01440764', 'n01443537']


@pytest.fixture
def unpacked_val(tmp_path, monkeypatch):
    monkeypatch.setenv('AXELERA_FRAMEWORK', str(FRAMEWORK))
    monkeypatch.setenv('AXELERA_S3_AVAILABLE', '0')
    for i, wnid in enumerate(WNIDS):
        (tmp_path / 'val' / wnid).mkdir(parents=True)
        Image.new('RGB', (4, 4)).save(tmp_path / 'val' / wnid / f'img{i}.JPEG')
    return tmp_path


def test_reads_unpacked_split_without_devkit_or_meta(unpacked_val):
    ds = ImageNet(None, unpacked_val, {'split': 'val'})

    assert ds.targets == [0, 1]
    assert ds.wnids == WNIDS
    _, target, name = ds[1]
    assert (target, name) == (1, 'img1')


@pytest.mark.parametrize('with_meta', [False, True])
def test_non_wnid_directory_is_not_a_class(unpacked_val, with_meta):
    if with_meta:
        torch.save(({w: (f'name-{w}',) for w in WNIDS}, []), unpacked_val / 'meta.bin')
    stray = unpacked_val / 'val' / '.ipynb_checkpoints'
    stray.mkdir()
    Image.new('RGB', (4, 4)).save(stray / 'img-checkpoint.JPEG')

    ds = ImageNet(None, unpacked_val, {'split': 'val'})

    assert ds.wnids == WNIDS
    assert ds.targets == [0, 1]


def test_meta_file_still_supplies_class_names(unpacked_val):
    torch.save(({w: (f'name-{w}',) for w in WNIDS}, []), unpacked_val / 'meta.bin')

    ds = ImageNet(None, unpacked_val, {'split': 'val'})

    assert ds.targets == [0, 1]
    assert ds.classes == [(f'name-{w}',) for w in WNIDS]
