import logging
import operator
from collections.abc import Mapping, Sequence
from functools import reduce
from types import MappingProxyType
from typing import Literal

import numpy as np
import pandas as pd
import pyro
import pyro.distributions as dist
import torch
from pyro.distributions import constraints
from pyro.nn import PyroParam

from ..datasets import MofaFlexDataset
from ..pcgse import pcgse_test
from ..settings import settings
from ..utils import Matrix, MeanStd, PyroParameterDict
from .base import Prior

_logger = logging.getLogger(__name__)


class Horseshoe(Prior):
    """Horseshoe sparsity-inducing prior."""

    def on_train_start(
        self,
        rng: np.random.Generator,
        n_factors: int,
        n_nonfactors: Mapping[str, int],
        init_tensor: Mapping[str, Mapping[Literal["loc", "scale"], Matrix[np.floating]]] | None = None,
    ):
        init_loc: float = 0.0
        init_scale: float = 0.1
        regularized: bool = True

        self._regularized = regularized

        self._global_scale_locs = PyroParameterDict()
        self._inter_scale_locs = PyroParameterDict()
        self._local_scale_locs = PyroParameterDict()
        self._caux_locs = PyroParameterDict()
        self._locs = PyroParameterDict()

        self._global_scale_scales = PyroParameterDict()
        self._inter_scale_scales = PyroParameterDict()
        self._local_scale_scales = PyroParameterDict()
        self._caux_scales = PyroParameterDict()
        self._scales = PyroParameterDict()

        for name in self._names:
            self._global_scale_locs[name] = PyroParam(torch.full((1,), init_loc))
            self._global_scale_scales[name] = PyroParam(
                torch.full((1,), init_scale), constraint=constraints.softplus_positive
            )
            self._inter_scale_locs[name] = PyroParam(torch.full((1, n_factors), init_loc))
            self._inter_scale_scales[name] = PyroParam(
                torch.full((1, n_factors), init_scale), constraint=constraints.softplus_positive
            )
            self._local_scale_locs[name] = PyroParam(torch.full((n_nonfactors[name], n_factors), init_loc))
            self._local_scale_scales[name] = PyroParam(
                torch.full((n_nonfactors[name], n_factors), init_scale), constraint=constraints.softplus_positive
            )
            self._caux_locs[name] = PyroParam(torch.full((n_nonfactors[name], n_factors), init_loc))
            self._caux_scales[name] = PyroParam(
                torch.full((n_nonfactors[name], n_factors), init_scale), constraint=constraints.softplus_positive
            )

            if init_tensor is not None:
                loc = init_tensor[name]["loc"]
                scale = init_tensor[name]["scale"]
            else:
                loc = torch.full((n_nonfactors[name], n_factors), init_loc)
                scale = torch.full((n_nonfactors[name], n_factors), init_scale)
            self._locs[name] = PyroParam(loc)
            self._scales[name] = PyroParam(scale, constraint=constraints.softplus_positive)

    def _get_prior_scale(self, name: str, factor_plate: pyro.plate, nonfactor_plate: pyro.plate, **kwargs):
        return None

    def _model(
        self, id: str, name: str, factor_plate: pyro.plate, nonfactor_plate: pyro.plate, **kwargs
    ) -> torch.Tensor:
        global_scale = pyro.sample(f"{id}_global_scale_z_{name}", dist.HalfCauchy(torch.ones((1,))))
        with factor_plate:
            inter_scale = pyro.sample(f"{id}_inter_scale_z_{name}", dist.HalfCauchy(torch.ones((1,))))
            with nonfactor_plate:
                local_scale = pyro.sample(f"{id}_local_scale_z_{name}", dist.HalfCauchy(torch.ones((1,))))
                local_scale = local_scale * inter_scale * global_scale
                if self._regularized:
                    caux = pyro.sample(
                        f"{id}_caux_z_{name}", dist.InverseGamma(torch.full((1,), 0.5), torch.full((1,), 0.5))
                    )
                    c = torch.sqrt(caux)
                    if (
                        prior_scale := self._get_prior_scale(name, factor_plate, nonfactor_plate, **kwargs)
                    ) is not None:
                        c = c * prior_scale
                    local_scale = (c * local_scale) / torch.sqrt(c**2 + local_scale**2)
                return pyro.sample(f"{id}_z_{name}", dist.Normal(torch.zeros((1,)), local_scale))

    def _guide(
        self, id: str, name: str, factor_plate: pyro.plate, nonfactor_plate: pyro.plate, **kwargs
    ) -> torch.Tensor:
        pyro.sample(
            f"{id}_global_scale_z_{name}",
            dist.LogNormal(self._global_scale_locs[name], self._global_scale_scales[name]),
        )
        with factor_plate:
            pyro.sample(
                f"{id}_inter_scale_z_{name}",
                dist.LogNormal(self._inter_scale_locs[name], self._inter_scale_scales[name]),
            )
            with nonfactor_plate as index:
                local_scale_loc = self._local_scale_locs[name].index_select(nonfactor_plate.dim, index)
                local_scale_scale = self._local_scale_scales[name].index_select(nonfactor_plate.dim, index)
                pyro.sample(f"{id}_local_scale_z_{name}", dist.LogNormal(local_scale_loc, local_scale_scale))

                if self._regularized:
                    caux_loc = self._caux_locs[name].index_select(nonfactor_plate.dim, index)
                    caux_scale = self._caux_scales[name].index_select(nonfactor_plate.dim, index)
                    pyro.sample(f"{id}_caux_z_{name}", dist.LogNormal(caux_loc, caux_scale))

                return pyro.sample(
                    f"{id}_z_{name}",
                    dist.Normal(
                        self._locs[name].index_select(nonfactor_plate.dim, index),
                        self._scales[name].index_select(nonfactor_plate.dim, index),
                    ),
                )

    @property
    def posterior(self) -> MeanStd:
        posteriors = MeanStd({}, {})
        for name in self._names:
            posteriors.mean[name] = self._locs[name]
            posteriors.std[name] = self._scales[name]
        return posteriors


class InformedHorseshoe(Horseshoe, factors=False):
    """Horseshoe prior with domain knowledge.

    Args:
        annotations_mkey: Key in `.varm` for the feature set annotations.
        annotation_confidence: Confidence in the provided feature annotation. Must be between 0 and 1.
            Smaller values make the model more likely to add features to the annotated pathways during
            training, while larger values encourage the model to more closely adhere to the provided annotations.
        pcgse_layer: The layer for each view to use for correlation adjustment during the PCGSE test. Must be one
            of the layers used by the view's likelihood.
    """

    _state_attrs = (
        "_annotation_confidence",
        "_annotations_mkey",
        "_annotations",
        "_informed_factors_start_idx",
        "_n_informed_factors",
        "_pcgse",
        "_pcgse_layer",
    )

    def __init__(
        self,
        names: str | Sequence[str],
        annotations_mkey: str | Mapping[str, str],
        annotation_confidence: float = 0.99,
        pcgse_layer: Mapping[str, str | None] | str | None = None,
    ):
        super().__init__(names)

        self._annotations_mkey = annotations_mkey
        self._annotation_confidence = annotation_confidence
        self._pcgse_layer = pcgse_layer

    def on_train_start(
        self,
        rng: np.random.Generator,
        n_factors: int,
        n_nonfactors: Mapping[str, int],
        init_tensor: Mapping[str, Mapping[Literal["loc", "scale"], Matrix[np.floating]]] | None = None,
    ):
        super().on_train_start(rng, n_factors, n_nonfactors, init_tensor)
        self._uninformed_scale = torch.as_tensor(self._uninformed_scale)[None, :]

    def _get_prior_scale(
        self,
        name: str,
        factor_plate: pyro.plate,
        nonfactor_plate: pyro.plate,
        hs_prior_scales: Mapping[str, torch.Tensor],
        **kwargs,
    ):
        try:
            return hs_prior_scales[name]
        except KeyError:
            return self._uninformed_scale

    def get_datasets(
        self, data: MofaFlexDataset, axis: Literal[0, 1], n_factors: int, n_nonfactors: Mapping[str, int]
    ) -> dict[str, dict[str, np.ndarray]]:
        self._uninformed_scale = np.asarray(data.cast_to(1 - self._annotation_confidence))[None]
        prior_scales = {
            name: np.clip(annotation.astype(data.cast_to) + (1 - self._annotation_confidence), 1e-8, 1.0)
            for name, annotation in self._annotations.items()
        }

        if n_factors > self._n_informed_factors:
            one = np.asarray(1, dtype=data.cast_to)
            prior_scales = {
                name: np.concatenate(
                    (
                        np.broadcast_to(one, (n_nonfactors[name], self._informed_factors_start_idx)),
                        scales,
                        np.broadcast_to(
                            one,
                            (
                                n_nonfactors[name],
                                n_factors - self._informed_factors_start_idx - self._n_informed_factors,
                            ),
                        ),
                    ),
                    axis=1,
                )
                for name, scales in prior_scales.items()
            }
            self._uninformed_scale = np.concatenate(
                (
                    np.broadcast_to(one, self._informed_factors_start_idx),
                    np.broadcast_to(self._uninformed_scale, self.n_informed_factors),
                    np.broadcast_to(one, n_factors - self._informed_factors_start_idx - self._n_informed_factors),
                )
            )

        return {"hs_prior_scales": prior_scales}

    def extend_factors(self, data: MofaFlexDataset, axis: Literal[0, 1], n_factors: int) -> list[str]:
        annotations = data.get_covariates(
            axis,
            mkey=self._annotations_mkey,
            filter_names=self.names,
            fill_value=lambda dt: False if dt == "boolean" or dt == np.bool else pd.NA,
        )
        if len(annotations) == 0:
            raise ValueError(f"No annotations found for key {self._annotations_mkey!r}.")

        for name, annot in annotations.items():
            if all(np.all((a.dtypes == np.bool) | (a.dtypes == "boolean")) for a in annot.values()):
                annot = reduce(operator.or_, annot.values())
            else:
                annot = (
                    pd.concat(annot, axis=0, names=["view", "feature"])
                    .groupby("feature")
                    .mean()
                    .rename_axis(index=None)
                )
            annotations[name] = annot

        annot_names_union, annot_names_intersection = reduce(
            lambda a, b: (a[0].union(b[0], sort=False), a[1].intersection(b[1], sort=False)),
            ((annot.columns, annot.columns) for annot in annotations.values()),
        )
        if annot_names_intersection.size / annot_names_union.size < 0.7:
            _logger.warning(
                f"Different views contain different annotations. Using the union of all annotations. "
                f"To create informed factors separately for each view, use different instances of {__class__.__name__}."
            )

        if pd.api.types.is_integer_dtype(annot_names_union.dtype):
            annotations_names = [f"Informed Factor {i + 1}" for i in range(len(annot_names_union))]
        else:
            annotations_names = annot_names_union.to_list()

        self._annotations = {
            name: annot.reindex(columns=annot_names_union, fill_value=False).to_numpy()
            for name, annot in annotations.items()
        }
        self._informed_factors_start_idx = n_factors
        self._n_informed_factors = len(annotations_names)

        return annotations_names

    def on_train_end(
        self,
        rng: np.random.Generator,
        data: MofaFlexDataset,
        factor_names: Sequence[str],
        nonfactor_names: Mapping[str, Sequence[str]],
        results: MeanStd,
        results_nonnegative: dict[str, bool],
        batch_size: int,
    ):
        self._pcgse = pcgse_test(
            rng,
            data,
            nonnegative_weights=results_nonnegative,
            annotations={
                name: pd.DataFrame(
                    annot,
                    index=nonfactor_names[name],
                    columns=factor_names[
                        self._informed_factors_start_idx : (self._informed_factors_start_idx + self._n_informed_factors)
                    ],
                )
                for name, annot in self._annotations.items()
            },
            weights={
                name: pd.DataFrame(res, index=nonfactor_names[name], columns=factor_names)
                for name, res in results.mean.items()
            },
            min_size=1,
            subsample=settings.subsample_size,
            layer=self._pcgse_layer,
        )

    @property
    def factors_subset(self) -> slice:
        return slice(self._informed_factors_start_idx, self._informed_factors_start_idx + self._n_informed_factors)

    @Prior._api
    @property
    def n_informed_factors(self) -> int:
        """Number of informed factors."""
        return self._n_informed_factors

    @Prior._api(has_factors=False)
    def get_significant_a̲x̲i̲s̲_annotations(self) -> Mapping[str, pd.DataFrame]:
        """Get the results of significance testing of annotations against factors.

        The significance testing is an implementation of PCGSE :cite:p:`pmid26300978`. While
        originally intended to assign annotations to uninformed factors, here it is used
        as a diagnostic plot to find factors that are mismatched to their annotations.

        Returns:
            PCGSE results for each view or `None` if the model does not have prior annotations.
        """
        return MappingProxyType(self._pcgse)

    @Prior._api(has_factors=True, factors_subset="factors_subset")
    @property
    def a̲x̲i̲s̲_annotations(self) -> Mapping[str, pd.DataFrame]:
        """Annotation matrices for each view."""
        return MappingProxyType(self._annotations)
