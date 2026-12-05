from pathlib import Path

import fsspec
import h5py
import pytest
import zarr

from kerchunk.hdf import SingleHdf5ToZarr
from kerchunk.utils import fs_as_store


@pytest.mark.parametrize(("encoding", "value", "expected"), [
    ("utf-8", "piñata", "piñata"),
    ("ascii", b"literal", "literal"),
])
def test_embed_scalar_string(tmp_path: Path, encoding, value, expected):
    path = tmp_path / "scalar.h5"
    with h5py.File(path, "w") as source:
        source.create_dataset("text", data=value, dtype=h5py.string_dtype(encoding))

    refs = SingleHdf5ToZarr(str(path), vlen_encode="embed").translate()
    store = fs_as_store(fsspec.filesystem("reference", fo=refs))
    result = zarr.open_group(store, mode="r")["text"]
    assert result.shape == ()
    assert result[()] == expected
