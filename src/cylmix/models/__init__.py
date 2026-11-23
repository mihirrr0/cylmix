"""Mixture model classes and their EM plug-ins."""

import json

from cylmix.em import Family
from cylmix.models.cylindrical import (
    CYL,
    CYL_FAMILY,
    IND,
    IND_FAMILY,
    GaussianVonMisesFamily,
    GaussianVonMisesMixture,
    design_matrix,
)
from cylmix.models.gmm4 import GMM4, GMM4Controls, GMM4Fit, fit_gmm4
from cylmix.models.hierarchical import (
    DEFAULT_CHILDREN,
    HIER,
    HIERF_FAMILY,
    HIERI_FAMILY,
    HierFamily,
    IsolatedHierFamily,
    hier_family,
)

# HIERF and HIERI are two fits of the one density class HIER, so both names lead to it.
MODEL_CLASSES: dict[str, type] = {
    "IND": IND,
    "CYL": CYL,
    "HIER": HIER,
    "HIERF": HIER,
    "HIERI": HIER,
    "GMM4": GMM4,
}
# Families fitted with the EM loop of this package. GMM4 is fitted by ``fit_gmm4``.
EM_FAMILIES: dict[str, Family] = {
    "IND": IND_FAMILY,
    "CYL": CYL_FAMILY,
    "HIERF": HIERF_FAMILY,
    "HIERI": HIERI_FAMILY,
}


def get_family(name: str) -> Family:
    """EM plug-in of the family with this name (HIERF and HIERI with the default L)."""
    try:
        return EM_FAMILIES[name]
    except KeyError:
        raise ValueError(
            f"unknown family {name!r}, expected one of {sorted(EM_FAMILIES)}"
        ) from None


def model_from_json(text: str):
    """Rebuild a model of any family from its ``to_json`` text."""
    family = json.loads(text)["family"]
    if family not in MODEL_CLASSES:
        raise ValueError(f"unknown family {family!r}, expected one of {sorted(MODEL_CLASSES)}")
    return MODEL_CLASSES[family].from_json(text)


__all__ = [
    "CYL",
    "CYL_FAMILY",
    "DEFAULT_CHILDREN",
    "EM_FAMILIES",
    "GMM4",
    "HIER",
    "HIERF_FAMILY",
    "HIERI_FAMILY",
    "IND",
    "IND_FAMILY",
    "MODEL_CLASSES",
    "GMM4Controls",
    "GMM4Fit",
    "GaussianVonMisesFamily",
    "GaussianVonMisesMixture",
    "HierFamily",
    "IsolatedHierFamily",
    "design_matrix",
    "fit_gmm4",
    "get_family",
    "hier_family",
    "model_from_json",
]
