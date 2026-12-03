import asyncio
import pytest
import re

import fsspec
import xarray as xr

from kerchunk.combine import auto_dask
from kerchunk.utils import refs_as_store
from kerchunk.zarr import ZarrToZarr

dask = pytest.importorskip("dask")


@pytest.mark.parametrize("n_batches", [1, 2, 3])
def test_simplest(m, n_batches):
    for i in range(4):
        m.pipe(
            {
                f"data{i}/.zgroup": b'{"zarr_format":2}',
                f"data{i}/data/.zarray": b'{"chunks":[3],"compressor": null,"dtype": "|i1",'
                b'"fill_value": 0,"filters": null,"order": "C",'
                b'"shape": [3],"zarr_format": 2}',
                f"data{i}/data/0": f"{i}{i}{i}".encode(),
            }
        )
    out = auto_dask(
        [f"memory:///data{i}" for i in range(4)],
        single_driver=ZarrToZarr,
        single_kwargs={"inline": 0},
        n_batches=n_batches,
        mzz_kwargs={
            "coo_map": {"count": re.compile(r".*(\d)")},
            "inline_threshold": 0,
            "coo_dtypes": {"count": "i4"},
        },
    )
    ds = xr.open_dataset(
        refs_as_store(out), engine="zarr", backend_kwargs={"consolidated": False}
    )
    assert ds["count"].values.tolist() == [0, 1, 2, 3]
    assert ds.data.shape == (4, 3)
    assert (ds.data.values.T == [48, 49, 50, 51]).all()


@pytest.fixture
def zarr_urls(tmp_path):
    urls = []
    for time in range(4):
        source = str(tmp_path / f"part-{time}.zarr")
        xr.Dataset(
            {"data": (("time", "site"), [[time, time + 10]])},
            coords={"time": [time], "site": [7, 9]},
        ).to_zarr(source, zarr_format=2, consolidated=False)
        urls.append(source)
    return urls


@pytest.mark.parametrize(
    ("scheduler", "identical_dims"),
    [("synchronous", ["site"]), ("processes", [])],
)
def test_parquet_output(zarr_urls, tmp_path, scheduler, identical_dims):
    pytest.importorskip("fastparquet")
    from fsspec.implementations.reference import LazyReferenceMapper

    path = str(tmp_path / "combined.parquet")
    out = LazyReferenceMapper.create(path, record_size=2)
    with dask.config.set(scheduler=scheduler, num_workers=2):
        result = auto_dask(
            zarr_urls,
            single_driver=ZarrToZarr,
            single_kwargs={"inline": 0},
            mzz_kwargs={
                "concat_dims": ["time"],
                "identical_dims": identical_dims,
                "out": out,
            },
            n_batches=2,
        )

    with xr.open_dataset(refs_as_store(path), engine="zarr", consolidated=False) as ds:
        assert ds.time.values.tolist() == [0, 1, 2, 3]
        assert ds.site.values.tolist() == [7, 9]
        assert ds.data.values.tolist() == [[0, 10], [1, 11], [2, 12], [3, 13]]
    assert isinstance(result, LazyReferenceMapper)


def test_output_from_running_event_loop(zarr_urls):
    out = {}

    async def combine():
        return auto_dask(
            zarr_urls,
            single_driver=ZarrToZarr,
            single_kwargs={},
            mzz_kwargs={"concat_dims": ["time"], "out": out},
            n_batches=1,
        )

    with dask.config.set(scheduler="threads", num_workers=1):
        result = asyncio.run(combine())
    with xr.open_dataset(
        refs_as_store(result), engine="zarr", consolidated=False
    ) as ds:
        assert ds.time.values.tolist() == [0, 1, 2, 3]
