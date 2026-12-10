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


def array_to_dask(arr: PossiblySparseMatrix | pd.DataFrame):
    import dask.array as da
    import dask.dataframe as dd

    if isinstance(arr, pd.DataFrame):
        return dd.from_pandas(arr, sort=False)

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


def anndata_to_dask(adata: AnnData):
    if adata.is_view:
        full_dask_adata = AnnData(
            X=array_to_dask(adata._adata_ref.X), obs=adata._adata_ref.obs, var=adata._adata_ref.var
        )  # AnnData does not support Dask DataFrames for var and obs
        dask_adata = full_dask_adata[adata._oidx, adata._vidx]
    else:
        dask_adata = AnnData(
            X=array_to_dask(adata.X), var=adata.var, obs=adata.obs
        )  # AnnData does not support Dask DataFrames for var and obs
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


def select_anndata_layer(adata: AnnData, layer: str | None = None):
    if layer is None:
        return adata
    else:
        if adata.is_view:
            selected = select_anndata_layer(adata._adata_ref, layer=layer)
            return selected[adata._oidx, adata._vidx]
        else:
            return AnnData(
                X=adata.layers[layer],
                obs=adata.obs,
                var=adata.var,
                obsm=adata.obsm,
                varm=adata.varm,
                obsp=adata.obsp,
                varp=adata.varp,
                uns=adata.uns,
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
