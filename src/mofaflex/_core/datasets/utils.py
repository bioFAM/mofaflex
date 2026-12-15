import logging
from collections import namedtuple
from collections.abc import Callable, Mapping
from contextlib import suppress
from importlib.util import find_spec
from typing import Union

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy.sparse import issparse

from ..utils import PossiblySparseMatrix

AlignmentMap = namedtuple("AlignmentMap", ["d2g", "g2d"])

_logger = logging.getLogger(__name__)


def have_dask():
    return find_spec("dask") is not None


def array_to_dask(arr: PossiblySparseMatrix | pd.DataFrame | None):
    if arr is None:
        return arr

    if isinstance(arr, pd.DataFrame):
        from xarray import Dataset

        return Dataset.from_dataframe(arr)

    import dask.array as da

    # dask >= 2024.12 unconditionally copies the input array in da.from_array, see https://github.com/dask/dask/pull/11524
    # this avoids the copy
    def arr_chunk(block_info=None):
        idx = block_info[None]["array-location"]
        chunk = arr[slice(*idx[0]), slice(*idx[1])]
        if issparse(chunk):
            chunk = chunk.toarray()
        return chunk

    return da.map_blocks(
        arr_chunk,
        chunks=da.core.normalize_chunks("auto", shape=arr.shape, dtype=arr.dtype),
        dtype=arr.dtype,
        meta=np.ndarray(shape=(0, 0), dtype=arr.dtype) if issparse(arr) else da.utils.meta_from_array(arr),
    )


def from_dask(data):
    if have_dask():
        import dask

        data = dask.compute(data, traverse=True, optimize_graph=True)[0]
    return data


def anndata_to_dask(adata: AnnData, convert_metadata: bool = True):
    if adata.is_view:
        full_dask_adata = anndata_to_dask(adata._adata_ref)
        dask_adata = full_dask_adata[adata._oidx, adata._vidx]
    else:
        obs = adata.obs
        var = adata.var
        if convert_metadata:
            if obs.shape[1] > 0:
                obs = array_to_dask(obs)
            if var.shape[1] > 0:
                var = array_to_dask(var)
        dask_adata = AnnData(
            X=array_to_dask(adata.X) if None not in adata.layers else None,
            layers={k: array_to_dask(v) for k, v in adata.layers.items()},
            obs=obs,
            var=var,
        )
    return dask_adata


_warned_dask = False


def warn_dask(logger: logging.Logger | None = None):
    global _warned_dask
    if _warned_dask:
        return
    if logger is None:
        logger = _logger
    logger.warning("Could not import dask. Data arrays may be copied, resulting in high memory usage.")
    _warned_dask = True


def select_anndata_layer(adata: AnnData, layer: Mapping[str | None, str | None]):
    if adata.is_view:
        selected = select_anndata_layer(adata._adata_ref, layer)
        return selected[adata._oidx, adata._vidx]

    layers = {
        k: X
        for k, v in layer.items()
        if v is None and (X := adata.X) is not None or (X := adata.layers.get(v)) is not None
    }
    return AnnData(
        layers=layers,
        obs=adata.obs,
        var=adata.var,
        obsm=adata.obsm,
        varm=adata.varm,
        # no unnecessary metadata: saves memory and time during concat in MofaFlexDataset.apply
        # obsp=adata.obsp,
        # varp=adata.varp,
        # uns=adata.uns,
    )


def dataframe_to_numpy_dtypes(df: pd.DataFrame | Mapping[str, pd.Series]):
    new_cols = {}
    for colname, col in df.items():
        with suppress(ValueError):
            match col.dtype:
                case pd.BooleanDtype():
                    col = col.astype(bool)
                case (
                    pd.core.arrays.integer.IntegerDtype(type=dtype) | pd.core.arrays.floating.FloatingDtype(type=dtype)
                ):
                    col = col.astype(dtype)
        new_cols[colname] = col
    return pd.DataFrame(new_cols)


def align_dataframe(
    df,
    new_index,
    fill_value: Callable[[np.dtype | pd.api.extensions.ExtensionDtype], Union[*np.ScalarType]] = lambda _: pd.NA,
):
    df = df.convert_dtypes()
    new_cols = {}
    for colname in df.columns:
        col = df[colname]
        new_cols[colname] = col.reindex(new_index, fill_value=fill_value(col.dtype))
    return dataframe_to_numpy_dtypes(new_cols)
