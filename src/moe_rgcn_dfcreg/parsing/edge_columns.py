import re
from typing import Dict, List, Tuple

# ============================================================
# 2) Helpers: Parse CSV feature columns -> Graph schema
# ============================================================

REL_SUFFIXES = ["neg_st", "neg_wk", "pos_st", "pos_wk"]
REL2IDX = {name: i for i, name in enumerate(REL_SUFFIXES)}
NUM_REL = len(REL_SUFFIXES)

EDGE_COL_PATTERN = re.compile(r"^(?P<prefix>.+)_(?P<rel>neg_st|neg_wk|pos_st|pos_wk)$")


def parse_edge_columns(cols: List[str]) -> Tuple[List[Tuple[str, str]], Dict[Tuple[str, str], Dict[str, str]]]:
    """
    Parse columns of the form:
      <regionA>_<regionB>_<rel>
    where rel in {neg_st, neg_wk, pos_st, pos_wk}.

    Returns:
      edges: list of canonical undirected pairs (a,b) with a<b
      edge_map: (a,b) -> {rel: column_name}
    """
    edge_map: Dict[Tuple[str, str], Dict[str, str]] = {}

    for col in cols:
        m = EDGE_COL_PATTERN.match(col)
        if not m:
            continue

        rel = m.group("rel")
        prefix = m.group("prefix")

        # Split at last underscore: prefix = "<regionA>_<regionB>"
        if "_" not in prefix:
            continue
        a, b = prefix.rsplit("_", 1)

        key = (a, b) if a < b else (b, a)
        edge_map.setdefault(key, {})
        edge_map[key][rel] = col

    edges = sorted(edge_map.keys())
    return edges, edge_map