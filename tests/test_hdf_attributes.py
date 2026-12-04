import json

import h5py
import numpy as np
import pytest
import zarr

from kerchunk.hdf import SingleHdf5ToZarr
from kerchunk.utils import refs_as_store


@pytest.mark.parametrize("location", ["", "group", "group/data"])
@pytest.mark.parametrize(
    "value",
    [
        np.arange(6, dtype="i8").reshape(2, 3),
        np.array([[0.5, 1.5], [2.5, 3.5]], dtype="f4"),
        np.array([[True, False], [False, True]]),
        np.array([[b"left", b"right"], [b"up", b"down"]]),
        np.arange(8, dtype="u8").reshape(2, 2, 2) + 2**53,
    ],
    ids=["integers", "floats", "booleans", "strings", "uint64_3d"],
)
def test_multidimensional_attributes(tmp_path, location, value):
    path = tmp_path / "attributes.h5"
    with h5py.File(path, "w") as source:
        source.create_group("group")
        source.create_dataset("group/data", data=np.arange(4, dtype="i4"))
        source[location or "/"].attrs["calibration"] = value
    translator = SingleHdf5ToZarr(str(path))
    try:
        refs = translator.translate()
    finally:
        translator.close()
    expected = value.astype(str).tolist() if value.dtype.kind == "S" else value.tolist()
    key = f"{location}/.zattrs" if location else ".zattrs"
    assert json.loads(refs["refs"][key])["calibration"] == expected
    # Exercise a real reference-store consumer and JSON serialization, not just metadata construction.
    refs = json.loads(json.dumps(refs))
    group = zarr.open_group(refs_as_store(refs), zarr_format=2, use_consolidated=False)
    node = group[location] if location else group
    assert node.attrs["calibration"] == expected
    np.testing.assert_array_equal(group["group/data"][:], np.arange(4, dtype="i4"))


@pytest.mark.parametrize(
    "value", [np.int64(7), np.array([1, 2, 3]), np.array([b"a", b"b"])]
)
def test_existing_attribute_shapes(tmp_path, value):
    path = tmp_path / "attributes.h5"
    with h5py.File(path, "w") as source:
        source.attrs["value"] = value
    translator = SingleHdf5ToZarr(str(path))
    try:
        attrs = json.loads(translator.translate()["refs"][".zattrs"])
    finally:
        translator.close()
    expected = value.astype(str).tolist() if value.dtype.kind == "S" else value.tolist()
    assert attrs["value"] == expected


def test_unsupported_complex_attribute_keeps_string_fallback(tmp_path):
    path = tmp_path / "attributes.h5"
    with h5py.File(path, "w") as source:
        source.attrs["value"] = np.array([[1 + 2j, 3 + 4j]])
    translator = SingleHdf5ToZarr(str(path))
    try:
        attrs = json.loads(translator.translate()["refs"][".zattrs"])
    finally:
        translator.close()
    assert attrs["value"] == "[[(1+2j), (3+4j)]]"
