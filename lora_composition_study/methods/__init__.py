"""Independent composition implementations sharing the study contract."""

from .cat_soup import compose as compose_cat_soup
from .knots import merge as merge_knots_ties

__all__ = ("compose_cat_soup", "merge_knots_ties")
