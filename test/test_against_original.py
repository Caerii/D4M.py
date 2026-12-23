"""Compare this checkout with an untouched checkout of the original project on many small random arrays.

The original is not part of this repository. To run these tests, clone it somewhere else and point to it:

    git clone https://github.com/Accla/D4M.py ../d4m-original
    git -C ../d4m-original checkout 242b57b
    D4M_ORIGINAL=../d4m-original python -m pytest test/test_against_original.py

Results must match exactly: keys, values, dtypes, the stored order of the sparse matrix, exceptions and warnings.
The only accepted difference is the debugging output that the original prints while selecting.
"""
import contextlib
import importlib
import io
import operator
import os
import sys
import warnings

import numpy as np
import pytest
from scipy import sparse

import D4M.assoc
import D4M.util

ORIGINAL = os.environ.get("D4M_ORIGINAL")
SEEDS = int(os.environ.get("D4M_ORIGINAL_SEEDS", "400"))

pytestmark = pytest.mark.skipif(
    ORIGINAL is None or D4M._sparse.selected_splinalg_library != "scipy.sparse",
    reason="D4M_ORIGINAL does not point to an original checkout, or SciPy is not the backend",
)


class Version:
    """One implementation of D4M."""

    def __init__(self, assoc, util):
        self.assoc, self.util, self.Assoc = assoc, util, assoc.Assoc


def load_original():
    """Import the original checkout beside the current one."""
    root = os.path.abspath(ORIGINAL)
    current = {name: sys.modules.pop(name) for name in list(sys.modules) if name.split(".")[0] == "D4M"}
    sys.path.insert(0, root)
    try:
        assoc = importlib.import_module("D4M.assoc")
        util = importlib.import_module("D4M.util")
    finally:
        sys.path.remove(root)
        for name in list(sys.modules):
            if name.split(".")[0] == "D4M":
                del sys.modules[name]
        sys.modules.update(current)
    assert os.path.abspath(assoc.__file__).startswith(root)
    assert assoc is not D4M.assoc
    return Version(assoc, util)


@pytest.fixture(scope="module")
def versions():
    return load_original(), Version(D4M.assoc, D4M.util)


# Exact descriptions of results

# Old versions of scipy choose between 32 and 64 bits for the indices of a matrix by how it was made. This does not change
# a result, so compare this detail only for current versions.
CURRENT_SCIPY = sparse.coo_array([[1]]).tocsr().tocoo().has_canonical_format


def describe(thing):
    """Turn a result into nested tuples that are equal only if the results are identical."""
    if isinstance(thing, np.ndarray):
        if thing.dtype == object:
            return "array", "object", thing.shape, tuple(describe(item) for item in thing.tolist())
        if thing.dtype.char == "g":  # The bytes of np.longdouble include unused ones with arbitrary contents
            return "array", thing.dtype.str, thing.shape, tuple(repr(item) for item in thing.ravel())
        return "array", thing.dtype.str, thing.shape, thing.tobytes()
    if type(thing).__name__ == "Assoc":
        adj = thing.adj if CURRENT_SCIPY else thing.adj.tocoo()  # Old versions of scipy also return CSR in one case
        return (
            "Assoc", describe(thing.row), describe(thing.col), describe(thing.val),
            type(adj).__name__, adj.format, tuple((type(size).__name__, size) for size in adj.shape),
            *(describe(indices if CURRENT_SCIPY else indices.astype(np.int64)) for indices in (adj.row, adj.col)),
            describe(adj.data),
            bool(adj.has_canonical_format),
        )
    if isinstance(thing, (list, tuple)):
        return type(thing).__name__, tuple(describe(item) for item in thing)
    if isinstance(thing, dict):
        return "dict", tuple((describe(key), describe(value)) for key, value in thing.items())
    return type(thing).__name__, repr(thing)


PARTS = [
    "kind", "row", "col", "val", "adj type", "adj format", "adj shape", "adj row", "adj col", "adj data", "canonical flag"
]


def difference(actual, expected):
    """Short text naming the first place where two descriptions differ."""
    if isinstance(actual, tuple) and isinstance(expected, tuple) and len(actual) == len(expected):
        for index, (mine, theirs) in enumerate(zip(actual, expected)):
            if mine != theirs:
                place = PARTS[index] if actual[0] == "Assoc" else str(index)
                return place + " > " + difference(mine, theirs)
    return repr(actual)[:100] + " instead of " + repr(expected)[:300]


def buffers(thing):
    """All numpy arrays reachable from a result."""
    if isinstance(thing, np.ndarray):
        return [thing]
    if type(thing).__name__ == "Assoc":
        return [
            array for array in (thing.row, thing.col, thing.val, thing.adj.data, *getattr(thing.adj, "coords", ()))
            if isinstance(array, np.ndarray)
        ]
    if isinstance(thing, (list, tuple)):
        return [array for item in thing for array in buffers(item)]
    return []


def shared(result, arguments):
    """Which of the result's arrays share memory with which of the arguments' arrays."""
    return {
        (i, j)
        for i, mine in enumerate(buffers(result))
        for j, theirs in enumerate(buffers(arguments))
        if np.may_share_memory(mine, theirs)
    }


def outcome(function, arguments):
    """Everything observable about one call."""
    with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stdout(io.StringIO()) as printed:
        warnings.simplefilter("always")
        try:
            result = function(*arguments)
            answer = ("returned", describe(result))
            sharing = shared(result, arguments)
        except Exception as error:
            result, sharing = None, set()
            answer = ("raised", type(error).__name__, str(error))
    messages = sorted((warning.category.__name__, str(warning.message)) for warning in caught)
    return {
        "answer": answer,
        "arguments afterwards": describe(arguments),
        "warnings": messages,
        "printed": sorted(printed.getvalue().splitlines()),  # Lines from iterating over a set have no fixed order
    }, result, sharing


def assert_same(versions, function, original_arguments, current_arguments, label, printed=True):
    """Call function(version, *arguments) for both versions and compare everything."""
    original, current = versions
    expected, original_result, expected_sharing = outcome(lambda *a: function(original, *a), original_arguments)
    actual, current_result, sharing = outcome(lambda *a: function(current, *a), current_arguments)
    for aspect in expected:
        if aspect == "printed" and not printed:
            continue
        if actual[aspect] != expected[aspect]:
            pytest.fail(label + ": " + aspect + " > " + difference(actual[aspect], expected[aspect]), pytrace=False)
    assert sharing <= expected_sharing, label + ": result newly shares memory with its arguments"
    return original_result, current_result


# Random inputs

ALPHABETS = ["ab", "abc0189", "aéßz", "xяж中", "a\U0001F600\U0001F601b", "a b-_"]
AGGREGATES = [
    "add", "times", "min", "max", "first", "last", min, max, operator.add,
    lambda x, y: x, lambda x, y: str(x) + str(y), "unique",
]


def random_strings(rng, size, distinct, longest=12, empty=True):
    alphabet = list(ALPHABETS[rng.integers(len(ALPHABETS))])
    longest = int(rng.integers(1, longest + 1))
    pool = [
        "".join(rng.choice(alphabet, rng.integers(0 if empty else 1, longest + 1)))
        for _ in range(distinct)
    ]
    array = np.array([pool[i] for i in rng.integers(0, distinct, size)], dtype=str)
    if rng.random() < 0.3:
        array = array.astype("U" + str(longest + int(rng.integers(1, 9))))  # wider than necessary
    return array


def random_numbers(rng, size, distinct):
    kind = rng.integers(9)
    whole = rng.integers(-distinct, distinct + 1, size)
    if kind == 0:
        return whole
    if kind == 1:
        return whole * 0.1
    if kind == 2:
        return whole.astype(np.int32)
    if kind == 3:
        return (whole / 3).astype(np.float32)
    if kind == 4:
        numbers = whole.astype(float)
        numbers[(whole == 0) & (rng.random(size) < 0.5)] = -0.0
        return numbers
    if kind == 5:
        return np.abs(whole).astype(np.uint8)
    if kind == 6:
        return (whole / 4).astype(np.float16)
    if kind == 7:
        return (whole / 4).astype(np.longdouble)
    numbers = whole.astype(float)
    numbers[rng.random(size) < 0.1] = rng.choice([np.nan, np.inf, -np.inf])
    return numbers


def random_keys(rng, size, distinct, kind):
    return random_strings(rng, size, distinct) if kind == "string" else random_numbers(rng, size, distinct)


def reshape_input(rng, array):
    """Occasionally hand the same data over in another accepted form."""
    choice = rng.random()
    if choice < 0.1:
        return array.tolist()
    if choice < 0.15 and array.dtype.kind == "U" and array.size and not any("," in item for item in array.tolist()):
        return ",".join(array.tolist()) + ","
    if choice < 0.2 and array.size:
        return array[:1]
    if choice < 0.25:
        return array.astype(object)
    if choice < 0.3:
        return np.repeat(array, 2)[::2]  # not contiguous
    if choice < 0.33 and array.dtype.kind in "iuf":
        return array.astype(array.dtype.newbyteorder())
    return array


def random_triples(rng, row_kind=None, col_kind=None, val_kind=None):
    size = int(rng.choice([0, 1, 2, 5, 20, 60, 200], p=[0.05, 0.05, 0.1, 0.2, 0.3, 0.2, 0.1]))
    distinct = int(rng.integers(1, 30))
    kinds = ["string", "number"]
    row = random_keys(rng, size, distinct, row_kind or rng.choice(kinds))
    col = random_keys(rng, size, int(rng.integers(1, 30)), col_kind or rng.choice(kinds))
    val = random_keys(rng, size, distinct, val_kind or rng.choice(kinds))
    return row, col, val


def clean_kinds(rng):
    return {name: str(rng.choice(["string", "number"])) for name in ("row_kind", "col_kind", "val_kind")}


def random_selection(rng, keys, util_name=None):
    """A function of a version's util module returning a selection."""
    keys = keys if len(keys) else np.array(["a"])
    picks = keys[rng.integers(0, len(keys), int(rng.integers(1, 6)))]
    low, high = np.sort(keys[rng.integers(0, len(keys), 2)]) if keys.dtype != object else keys[:2].repeat(2)[:2]
    size = len(keys)
    options = [
        lambda util: slice(None),
        lambda util: slice(None),
        lambda util: ":",
        lambda util: slice(1, None, 2),
        lambda util: slice(None, None, -1),
        lambda util: slice(size, None),
        lambda util: picks,
        lambda util: picks.tolist(),
        lambda util: int(size // 2),
        lambda util: -1,
        lambda util: [0, -1],
        lambda util: [0, size],
        lambda util: np.arange(size) % 2 == 0,
        lambda util: np.zeros(size, dtype=bool),
        lambda util: ["not there", "nor this"],
        lambda util: 0.5,
        lambda util: (lambda given: [i for i in range(len(given)) if i % 3 == 0]),
    ]
    if keys.dtype.kind == "U":
        options += [
            lambda util: [low, ":", high],
            lambda util: [":", high],
            lambda util: [low, ":"],
            lambda util: ["a", ":", "b", ":"],
            lambda util: util.startswith([str(item)[:2] for item in picks]),
            lambda util: util.startswith("a,"),
            lambda util: util.contains([str(item)[1:3] for item in picks]),
            lambda util: util.startswith(""),
            lambda util: util.startswith([1, 2]),
        ] * 2
    return options[rng.integers(len(options))]


def build(version, *arguments, **options):
    return version.Assoc(*arguments, **options)


def random_matrix_input(rng):
    """Arguments for building from a sparse matrix as is, which need not be tidy: there may be more keys than rows and
    columns, explicit zeros, repeated entries, empty rows and columns, unused values, and integers."""
    keys = [np.array(["k" + str(i) for i in range(9)]), np.arange(9)][rng.integers(2)]
    row, col = (np.sort(rng.choice(keys, int(rng.integers(1, 9)), replace=False)) for _ in range(2))
    shape = tuple(max(len(keys) - int(rng.integers(0, 3)), 1) for keys in (row, col))
    count = int(rng.integers(0, 25))
    places = tuple(rng.integers(0, size, count) for size in shape)
    if rng.random() < 0.6:
        order = np.unique(places[0] * shape[1] + places[1])
        places, count = (order // shape[1], order % shape[1]), len(order)
    lowest = int(rng.integers(0, 2))
    if rng.random() < 0.6:
        val, data = 1.0, rng.integers(-3 * (1 - lowest), 4, count) * [1, 0.1, 1.0][rng.integers(3)]
    else:
        val, data = np.array(["p", "q", "s", "t"]), rng.integers(lowest, 5, count)
        if len(np.unique(places[0] * shape[1] + places[1])) < count:
            data = np.ones(count, dtype=int)  # Sums must still be indices of values
    return row, col, val, sparse.coo_array((data, places), shape=shape)


def disturb(rng, pair):
    """Change the entries of the matrix by hand, as users may, which scipy.sparse does not notice."""
    if any(A.adj.format != "coo" or A.adj.nnz < 2 for A in pair):
        return
    choice, order = rng.integers(4), rng.permutation(pair[0].adj.nnz)
    for A in pair:
        adj = A.adj
        if choice == 0:
            adj.row = adj.shape[0] - 1 - adj.row
        elif choice == 1:
            adj.col[:] = adj.col[::-1].copy()
        elif choice == 2:
            adj.row[:], adj.col[:], adj.data[:] = adj.row[order], adj.col[order], adj.data[order]
        else:
            adj.row[:] = adj.row // 2  # Repeats positions


def pair_of_operands(rng, versions):
    """Two random associative arrays, each built by both versions, sometimes with matrices changed by hand."""
    pairs = undisturbed_pair_of_operands(rng, versions)
    for pair in pairs:
        if pair[0] is not None and rng.random() < 0.1:
            disturb(rng, pair)
    return pairs


def undisturbed_pair_of_operands(rng, versions):
    """Two random associative arrays, each built by both versions; the second often overlaps with the first."""
    if rng.random() < 0.35:
        inputs = [random_matrix_input(rng) for _ in range(2)]
        return [
            tuple(build(version, *arguments, aggregate="unique") for version in versions) for arguments in inputs
        ]

    kinds = clean_kinds(rng)
    row, col, val = random_triples(rng, **kinds)
    choice = rng.random()
    if choice < 0.5 and len(row):
        keep = rng.random(len(row)) < 0.6
        other = row[keep], col[keep][::-1], val[keep]
    elif choice < 0.6:
        other = row, col, val
    else:
        if rng.random() < 0.3:
            kinds = clean_kinds(rng)
        other = random_triples(rng, **kinds)
    pairs = []
    prevent_upcasting = bool(rng.random() < 0.3)
    for triples in ((row, col, val), other):
        def function(version, *arguments):
            return build(version, *arguments, prevent_upcasting=prevent_upcasting)

        pairs.append(assert_same(versions, function, triples, triples, "build operand"))
    # Work with results of earlier operations as well, whose matrices are stored in another order
    if rng.random() < 0.5 and pairs[0][0] is not None:
        chosen = [
            lambda version, A: A.transpose().transpose(),
            lambda version, A: A[:, :],
            lambda version, A: A[1:, :],
            lambda version, A: A * A,
            lambda version, A: A + A,
        ][rng.integers(5)]
        changed = assert_same(versions, chosen, (pairs[0][0],), (pairs[0][1],), "prepare operand", printed=False)
        if changed[0] is not None:
            pairs[0] = changed
    return pairs


@pytest.mark.parametrize("seed", range(SEEDS))
def test_build(versions, seed):
    """Building from triples, with every way of handling collisions."""
    rng = np.random.default_rng([1, seed])
    row, col, val = (reshape_input(rng, array) for array in random_triples(rng))
    if rng.random() < 0.2:
        val = [1, 1.0, "x", "", 0, np.float64(2.5)][rng.integers(6)]
    if rng.random() < 0.05 and isinstance(row, np.ndarray):
        row = row[:-1]
    for aggregate in AGGREGATES:
        for options in ({}, {"prevent_upcasting": True}, {"convert_val": True}):
            def function(version, *arguments):
                return build(version, *arguments, aggregate=aggregate, **options)

            assert_same(versions, function, (row, col, val), (row, col, val), str((aggregate, options)))


@pytest.mark.parametrize("seed", range(12))
def test_larger(versions, seed):
    """A few arrays large enough to have many entries per row, and keys that need many bits."""
    rng = np.random.default_rng([10, seed])
    size = int(rng.integers(2000, 6000))
    makers = [
        lambda: random_strings(rng, size, 300, longest=40),
        lambda: rng.integers(-2 ** 62, 2 ** 62, 300)[rng.integers(0, 300, size)],
        lambda: rng.integers(-2 ** 63, 2 ** 63 - 1, size),
        lambda: rng.integers(0, 2 ** 64 - 1, 50, dtype=np.uint64)[rng.integers(0, 50, size)],
        lambda: rng.integers(0, 40, size),
        lambda: rng.integers(0, 40, size) * 0.1,
    ]
    row, col = makers[rng.integers(len(makers))](), makers[rng.integers(len(makers))]()
    val = np.round(rng.normal(size=size), 1) if seed % 2 else random_strings(rng, size, 50, longest=5)
    for aggregate in ("add", "times", "min", "max", "first", "last"):
        def function(version, *arguments):
            return build(version, *arguments, aggregate=aggregate)

        triples = (row, col, val)
        if val.dtype.kind == "U" and aggregate == "times":
            continue
        pair = assert_same(versions, function, triples, triples, aggregate)
    original, current = pair
    calls = [
        lambda version, A: A[A.row[3:5], :],
        lambda version, A: A[:, A.col[5:20]],
        lambda version, A: A[A.row[::3], A.col[::2]],
        lambda version, A: A + A[1:, :],
        lambda version, A: A * A[:, 1:],
        lambda version, A: A[:20, :].sqout(),
        lambda version, A: A.transpose()[:, A.row[3:5]],
        lambda version, A: (A.sum(0), A.sum(1), A.sum()),
        lambda version, A: A == A.get_val()[0],
    ]
    for index, function in enumerate(calls):
        assert_same(versions, function, (original,), (current,), "call " + str(index), printed=False)


@pytest.mark.parametrize("longest", [3, 6, 30])
def test_many_strings(versions, longest):
    """More strings than are encoded in one block."""
    rng = np.random.default_rng([11, longest])
    size = 40000
    row = random_strings(rng, size, 20000, longest=longest)
    col = random_strings(rng, size, 300, longest=longest)
    val = random_strings(rng, size, 5000, longest=longest)

    def function(version, *arguments):
        A = build(version, *arguments)
        return A, A + A.transpose(), A + A

    assert_same(versions, function, (row, col, val), (row, col, val), "many strings")


@pytest.mark.parametrize("seed", range(SEEDS))
def test_aggregate_triples(versions, seed):
    """The collision handling on its own, whose output order is that of first appearance."""
    rng = np.random.default_rng([2, seed])
    triples = random_triples(rng)
    for aggregate in AGGREGATES[4:]:
        operation = D4M.util.operation_dict().get(aggregate, aggregate)
        name = aggregate if isinstance(aggregate, str) else None

        def function(version, *arguments):
            func = version.util.operation_dict().get(name, operation)
            return version.util.aggregate_triples(*arguments, func)

        assert_same(versions, function, triples, triples, str(aggregate))


@pytest.mark.parametrize("seed", range(SEEDS))
def test_sorted_merges(versions, seed):
    """Unions and intersections of sorted keys, including unsorted input, which they accept."""
    rng = np.random.default_rng([3, seed])
    kind = rng.choice(["string", "number"])
    arrays = [random_keys(rng, int(rng.integers(0, 40)), int(rng.integers(1, 30)), kind) for _ in range(2)]
    if rng.random() < 0.1:
        arrays[1] = random_keys(rng, 5, 5, "string" if kind == "number" else "number")
    if rng.random() < 0.9:
        arrays = [np.unique(array) for array in arrays]
    if rng.random() < 0.2:
        arrays[1] = arrays[0].copy()
    calls = [
        lambda version, a, b: version.util.sorted_union(a, b),
        lambda version, a, b: version.util.sorted_union(a, b, return_index=True),
        lambda version, a, b: version.util.sorted_intersect(a, b),
        lambda version, a, b: version.util.sorted_intersect(a, b, return_index=True),
        lambda version, a, b: version.util.sorted_intersect(a, b, return_index_1=True),
        lambda version, a, b: version.util.sorted_intersect(a, b, return_index_2=True),
    ]
    for index, function in enumerate(calls):
        assert_same(versions, function, tuple(arrays), tuple(arrays), "merge " + str(index))


@pytest.mark.parametrize("seed", range(SEEDS))
def test_selection(versions, seed):
    """Selecting rows and columns in every supported way."""
    rng = np.random.default_rng([4, seed])
    (original, current), _ = pair_of_operands(rng, versions)
    if original is None:
        return
    for index in range(12):
        select_row, select_col = random_selection(rng, original.row), random_selection(rng, original.col)

        def function(version, A):
            return A[select_row(version.util), select_col(version.util)]

        assert_same(versions, function, (original,), (current,), "selection " + str(index), printed=False)


UNARY = {
    "transpose": lambda version, A: A.transpose(),
    "transpose in place": lambda version, A: A.transpose(copy=False),
    "sum": lambda version, A: A.sum(),
    "sum 0": lambda version, A: A.sum(0),
    "sum 1": lambda version, A: A.sum(1),
    "find": lambda version, A: A.find(),
    "find 0": lambda version, A: A.find(ordering=0),
    "find 1": lambda version, A: A.find(ordering=1),
    "triples": lambda version, A: A.triples(),
    "to_dict": lambda version, A: A.to_dict(),
    "to_dict2": lambda version, A: A.to_dict2(),
    "logical": lambda version, A: A.logical(),
    "logical in place": lambda version, A: A.logical(copy=False),
    "dropzeros": lambda version, A: A.dropzeros(copy=True),
    "condense": lambda version, A: A.condense(),
    "deepcondense": lambda version, A: A.deepcondense(),
    "copy": lambda version, A: A.copy(),
    "deepcopy": lambda version, A: A.deepcopy(),
    "nocol": lambda version, A: A.nocol(),
    "norow": lambda version, A: A.norow(),
    "diag": lambda version, A: A.diag(),
    "sqin": lambda version, A: A.sqin(),
    "sqout": lambda version, A: A.sqout(),
    "times number": lambda version, A: A @ 2.5,
    "times zero": lambda version, A: A @ 0,
    "get_val": lambda version, A: A.get_val(),
    "val2col": lambda version, A: version.assoc.val2col(A),
    "num_to_str": lambda version, A: version.assoc.num_to_str(A),
    "set_val": lambda version, A: A.set_val("z"),
    "set_adj": lambda version, A: A.set_adj(A.adj * 0),
    "set_adj same": lambda version, A: A.set_adj(A.adj.copy()),
    "set item": lambda version, A: A.__setitem__((A.row[0], "new"), 3),
    "is_canonical": lambda version, A: A.is_canonical(),
}


@pytest.mark.parametrize("name", UNARY)
def test_unary(versions, name):
    """Operations on a single associative array."""
    quiet = name in ("deepcondense", "set_val", "set_adj", "set_adj same")
    for seed in range(SEEDS):
        rng = np.random.default_rng([5, seed])
        (original, current), _ = pair_of_operands(rng, versions)
        if original is not None:
            assert_same(versions, UNARY[name], (original,), (current,), name + str(seed), printed=not quiet)


BINARY = {
    "add": lambda version, A, B: A + B,
    "subtract": lambda version, A, B: A - B,
    "elementwise": lambda version, A, B: A * B,
    "matmul": lambda version, A, B: A @ B,
    "matmul transposed": lambda version, A, B: A @ B.transpose(),
    "divide": lambda version, A, B: A.divide(B),
    "min": lambda version, A, B: A.min(B),
    "max": lambda version, A, B: A.max(B),
    "and": lambda version, A, B: A & B,
    "or": lambda version, A, B: A | B,
    "combine": lambda version, A, B: A.combine(B, lambda x, y: x),
    "combine last": lambda version, A, B: A.combine(B, "last"),
    "combine min": lambda version, A, B: A.combine(B, min),
    "combine max": lambda version, A, B: A.combine(B, max),
    "combine join": lambda version, A, B: A.combine(B, lambda x, y: str(y) + "-" + str(x)),
    "combine count": lambda version, A, B: A.combine(B, lambda x, y: 2),
    "semiring": lambda version, A, B: A.semiring_prod(B.transpose(), max, min),
    "catkeymul": lambda version, A, B: A.catkeymul(B.transpose()),
    "catvalmul": lambda version, A, B: A.catvalmul(B.transpose()),
    "equal": lambda version, A, B: version.assoc.assoc_equal(A, B),
    "==": lambda version, A, B: A == B,
    "!=": lambda version, A, B: A != B,
    "<": lambda version, A, B: A < B,
    ">": lambda version, A, B: A > B,
    "<=": lambda version, A, B: A <= B,
    ">=": lambda version, A, B: A >= B,
}


@pytest.mark.parametrize("name", BINARY)
def test_binary(versions, name):
    """Operations on two associative arrays."""
    quiet = name in ("elementwise", "divide", "and", "semiring")
    for seed in range(SEEDS):
        rng = np.random.default_rng([6, seed])
        (original_a, current_a), (original_b, current_b) = pair_of_operands(rng, versions)
        if original_a is None or original_b is None:
            continue
        assert_same(
            versions, BINARY[name], (original_a, original_b), (current_a, current_b), name + str(seed),
            printed=not quiet,
        )


@pytest.mark.parametrize("name", ["==", "!=", "<", ">", "<=", ">="])
def test_compare_with_value(versions, name):
    """Comparisons with a single value, of the right type or not."""
    for seed in range(SEEDS):
        rng = np.random.default_rng([7, seed])
        (original, current), _ = pair_of_operands(rng, versions)
        if original is None:
            continue
        values = np.array(original.get_val())
        others = [
            0, 1, -1.5, 0.1 * 3, float("nan"), float("inf"), True, None, 1j, 2 ** 70, np.int32(2), np.float32(0.1),
            "", "a", "a\0", "zz", np.str_("b"), b"a", [1, 2],
        ]
        if len(values):
            picked = values[rng.integers(len(values))]
            others += [picked, picked.item()]
            if values.dtype.kind == "f":
                others += [picked * (1 + 1e-5), picked * (1 - 1.001e-5), picked + 1e-8]
        for other in others:
            assert_same(
                versions, lambda version, A, value: BINARY[name](version, A, value),
                (original, other), (current, other), name + repr(other) + " seed " + str(seed),
            )


def test_compare_options(versions):
    """The generic comparison with its options and a custom function."""
    def positive_difference(x, y):
        return x > y

    for seed in range(SEEDS):
        rng = np.random.default_rng([8, seed])
        (original, current), _ = pair_of_operands(rng, versions)
        for options in ({}, {"inverse": True}, {"include_inverse": True}):
            for other in (1, "b"):
                assert_same(
                    versions, lambda version, A: A.compare(other, positive_difference, **options),
                    (original,), (current,), str((seed, options, other)),
                )


@pytest.mark.parametrize("seed", range(SEEDS))
def test_build_from_matrix(versions, seed):
    """Building from an existing sparse matrix, including one with explicit zeros and repeated entries."""
    rng = np.random.default_rng([9, seed])
    rows, cols, count = int(rng.integers(1, 9)), int(rng.integers(1, 9)), int(rng.integers(1, 30))
    row, col = np.array(["r" + str(i) for i in range(rows)]), np.arange(cols) * 1.5
    places = rng.integers(0, rows, count), rng.integers(0, cols, count)
    if rng.random() < 0.7:
        order = np.unique(places[0] * cols + places[1])
        places, count = (order // cols, order % cols), len(order)
    numbers = rng.integers(0, 4, count)
    for form in ("coo", "csr", "csc"):
        for val, data in ((1.0, numbers * 0.1), (np.array(["p", "q", "s"]), numbers), (np.array(["p", "q", "s"]), numbers * 0 + 2)):
            for aggregate in ("unique", "add"):
                adj = sparse.coo_array((data, places), shape=(rows, cols)).asformat(form)

                def function(version, matrix):
                    A = version.Assoc(row, col, val, matrix, aggregate=aggregate)
                    kept = A.deepcopy()
                    selected = kept[:, :]
                    return kept, selected, A.condense().deepcondense(), A.dropzeros(copy=True)

                original, current = versions
                expected = outcome(lambda matrix: function(original, matrix), (adj.copy(),))
                actual = outcome(lambda matrix: function(current, matrix), (adj.copy(),))
                if actual[0]["answer"] != expected[0]["answer"]:
                    pytest.fail(difference(actual[0]["answer"], expected[0]["answer"]), pytrace=False)
                assert actual[0]["warnings"] == expected[0]["warnings"]
