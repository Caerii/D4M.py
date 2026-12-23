import numpy as np
import os
from functools import lru_cache
from typing import Union, Tuple, Optional
import scipy.sparse as scisparse

supported_splinalg_libraries = {"scipy.sparse", "python-graphblas"}
selected_splinalg_library = os.environ.get("D4M_SPARSE_BACKEND", "scipy.sparse")

if selected_splinalg_library not in supported_splinalg_libraries:
    raise ValueError(
        "D4M_SPARSE_BACKEND must be one of "
        + ", ".join(sorted(supported_splinalg_libraries))
        + "."
    )


def _unsupported():
    raise Exception("A supported sparse linear algebra library must be selected.")


if selected_splinalg_library == "python-graphblas":
    import graphblas as gb  # Takes seconds, so only import it if it is used
    Sparse_Matrix = gb.Matrix
elif selected_splinalg_library == "scipy.sparse":
    Sparse_Matrix = Union[scisparse.coo_array, scisparse.csr_array, scisparse.csc_array, scisparse.sparray]
else:
    _unsupported()
    Sparse_Matrix = None


# Initialization, conversion, and canonicalization methods
# Whether this version of scipy.sparse remembers that a matrix is canonical when converting it from CSR to COOrdinate
# format. Matrices for which D4M skips this conversion get the same label, since scipy.sparse treats labeled matrices
# differently.
LABELS_CANONICAL = bool(scisparse.coo_array([[1]]).tocsr().tocoo().has_canonical_format)


@lru_cache(maxsize=None)
def _converts_to(char: str) -> str:
    """Character code of the dtype to which scipy.sparse turns the dtype with character code char along with the format."""
    return scisparse.coo_array((np.ones(1, dtype=char), ([0], [0])), shape=(1, 1)).tocsr().dtype.char


def keeps_dtype(dtype: np.dtype) -> bool:
    """Check whether scipy.sparse leaves dtype as it is when converting a matrix to CSR format. For example, old versions
    turn float16 into float32, and np.longdouble into np.float64 on Windows, where numpy considers these two equal."""
    return dtype.isnative and _converts_to(dtype.char) == dtype.char


def init(sparse_like, *args, **kwargs) -> Sparse_Matrix:
    try:
        if selected_splinalg_library == "python-graphblas":
            sparse_mat = gb.Matrix(sparse_like, *args, **kwargs)
        elif selected_splinalg_library == "scipy.sparse":
            sparse_mat = scisparse.coo_array(sparse_like, *args, **kwargs)
        else:
            sparse_mat = empty()
        return sparse_mat
    except ValueError as e:
        raise e


def from_coo(row: np.ndarray,
             col: np.ndarray,
             val: np.ndarray,
             shape: Optional[Tuple[int, int]] = None,
             dtype: Optional[Union[np.dtype, type[float], type[int]]] = None,
             canonical: bool = False
             ) \
        -> Sparse_Matrix:
    """
    Initialize a sparse matrix using COOrdinate format.
    :param row: numpy array of row indices
    :param col: numpy array of column indices
    :param val: numpy array of values OR a single value that is appropriately broadcast
    :param shape: Optional 2-tuple of integers indicating the desired shape of the initialized sparse matrix,
        default is None, in which case the appropriate shape is intuited from the row and col parameters
    :param dtype: Optional dtype to initialize the sparse matrix with, default is None, in which case the appropriate
        dtype is intuited from the val parameter
    :param canonical: Optional boolean promising that the entries are already sorted by row and then by column, without
        repeated positions, default is False
    :return: sparse_mat: the initialized sparse matrix defined by the COOrdinate format inputs row, col, val
    Notes:
        * row and col are assumed to be of equal size
        * if val is not a single value then its size is assumed to be equal to that of row and col
        * When scipy.sparse is the selected sparse linear algebra library, the default format for the initialized
            sparse matrix is COOrdinate in canonical format (i.e., so that values are sorted by row and then by column.
        * No guarantees are provided that the provided dtype parameter be respected by the underlying sparse linear
            algebra library
    """
    if selected_splinalg_library == "python-graphblas":
        shape = (None, None) if shape is None else shape
        row, col = _to_indices(row), _to_indices(col)
        sparse_mat = gb.Matrix.from_coo(row, col, val, nrows=shape[0], ncols=shape[1], dtype=dtype)
    elif selected_splinalg_library == "scipy.sparse":
        sparse_mat = scisparse.coo_array((val, (row, col)), shape=shape, dtype=dtype)
        if canonical and keeps_dtype(sparse_mat.dtype):
            sparse_mat.has_canonical_format = LABELS_CANONICAL
        else:
            sparse_mat = sparse_mat.tocsr().tocoo()
    else:
        sparse_mat = None
    return sparse_mat


def from_dense(np_mat: np.ndarray,
               missing_value: Union[int, float] = 0,
               dtype: Optional[Union[np.dtype, type[float], type[int]]] = None
               ) -> Sparse_Matrix:
    if selected_splinalg_library == "scipy.sparse":
        sparse_mat_out = scisparse.coo_array(np_mat, dtype=dtype)
        if missing_value == 0:
            sparse_mat_out.eliminate_zeros()
        else:
            # shift values so missing_value->0, then eliminate zeroes, then shift values back
            sparse_mat_out.data += -missing_value
            sparse_mat_out.eliminate_zeros()
            sparse_mat_out.data += missing_value
    elif selected_splinalg_library == "python-graphblas":
        sparse_mat_out = gb.Matrix.from_dense(np_mat, missing_value=missing_value, dtype=dtype)
    else:
        sparse_mat_out = empty()
    return sparse_mat_out


def empty() -> Sparse_Matrix:
    """
    Output an empty sparse matrix
    :return: sparse_mat_empty - a sparse matrix with no stored values and of shape (0, 0)
    """
    if selected_splinalg_library == "python-graphblas":
        sparse_mat_empty = gb.Matrix(gb.dtypes.FP64, nrows=0, ncols=0)
    elif selected_splinalg_library == "scipy.sparse":
        sparse_mat_empty = scisparse.coo_matrix(([], ([], [])), shape=(0, 0))
    else:
        sparse_mat_empty = "something went wrong"
    return sparse_mat_empty


def astype(sparse_mat: Sparse_Matrix,
           dtype: Union[np.dtype, type(int), type(float)]
           ) \
        -> Sparse_Matrix:
    """
    Change the existing dtype of the sparse matrix into a new dtype.
    :param sparse_mat: input sparse matrix whose dtype is going to be changed
    :param dtype: desired dtype for the output sparse matrix
    :return: sparse_mat_out: result of converting the dtype of sparse_mat
    """
    if selected_splinalg_library == "python-graphblas":
        sparse_mat_out = sparse_mat.dup(dtype=dtype)
    elif selected_splinalg_library == "scipy.sparse":
        sparse_mat_out = sparse_mat.astype(dtype)
    else:
        sparse_mat_out = None
    return sparse_mat_out


def to_coo(sparse_mat: Sparse_Matrix, copy: bool = True) -> Sparse_Matrix:
    if selected_splinalg_library == "python-graphblas":
        if copy:
            sparse_mat_out = sparse_mat.dup()
        else:
            sparse_mat_out = sparse_mat
    elif selected_splinalg_library == "scipy.sparse":
        # check if already in coo format and if not make a copy in coo format
        if sparse_mat.format == "coo":
            if copy:
                sparse_mat_out = sparse_mat.copy()
            else:
                sparse_mat_out = sparse_mat
        else:
            sparse_mat_out = sparse_mat.tocoo(copy=copy)
    else:
        sparse_mat_out = None
    return sparse_mat_out


def is_coo_format(sparse_mat: Sparse_Matrix) -> bool:
    if selected_splinalg_library == "scipy.sparse":
        is_coo = isinstance(sparse_mat, scisparse.coo_array)
    elif selected_splinalg_library == "python-graphblas":
        is_coo = True  # no explicit notion of format in python-graphblas, so always return True
    else:
        is_coo = False
    return is_coo


def to_csr(sparse_mat: Sparse_Matrix, copy: bool = True) -> Sparse_Matrix:
    if selected_splinalg_library == "python-graphblas":
        # do nothing, since format isn't an explicit feature of gb.Matrix
        if copy:
            sparse_mat_out = sparse_mat.dup()
        else:
            sparse_mat_out = sparse_mat
    elif selected_splinalg_library == "scipy.sparse":
        if sparse_mat.format == "csr":
            if copy:
                sparse_mat_out = sparse_mat.copy()
            else:
                sparse_mat_out = sparse_mat
        else:
            sparse_mat_out = sparse_mat.tocsr(copy=copy)
    else:
        sparse_mat_out = empty()
    return sparse_mat_out


def to_csc(sparse_mat: Sparse_Matrix, copy: bool = True) -> Sparse_Matrix:
    if selected_splinalg_library == "python-graphblas":
        # do nothing, since format isn't an explicit feature of gb.Matrix
        if copy:
            sparse_mat_out = sparse_mat.dup()
        else:
            sparse_mat_out = sparse_mat
    elif selected_splinalg_library == "scipy.sparse":
        if sparse_mat.format == "csc":
            if copy:
                sparse_mat_out = sparse_mat.copy()
            else:
                sparse_mat_out = sparse_mat
        else:
            sparse_mat_out = sparse_mat.tocsc(copy=copy)
    else:
        sparse_mat_out = empty()
    return sparse_mat_out


def to_array(sparse_mat: Sparse_Matrix) -> np.ndarray:
    if selected_splinalg_library == "python-graphblas":
        dense_mat = sparse_mat.to_dense(fill_value=0)
    elif selected_splinalg_library == "scipy.sparse":
        dense_mat = sparse_mat.toarray()
    else:
        dense_mat = np.ndarray(shape=(0,0))
    return dense_mat


def to_scipy(sparse_mat: Sparse_Matrix) -> scisparse.sparray:
    if selected_splinalg_library == "python-graphblas":
        scipy_mat = gb.io.to_scipy_sparse(sparse_mat, format='coo')
    elif selected_splinalg_library == "scipy.sparse":
        scipy_mat = sparse_mat
    else:
        scipy_mat = scisparse.coo_array(([], ([], [])))
    return scipy_mat


def sum_duplicates(sparse_mat: Sparse_Matrix) -> None:
    if selected_splinalg_library == "python-graphblas":
        pass  # doesn't seem to be a necessary thing for python-graphblas matrices
    elif selected_splinalg_library == "scipy.sparse":
        sparse_mat.sum_duplicates()
    else:
        pass
    return None


def eliminate_zeros(sparse_mat: Sparse_Matrix) -> None:
    if selected_splinalg_library == "python-graphblas":
        pass  # doesn't seem to be a necessary thing for python-graphblas matrices
    elif selected_splinalg_library == "scipy.sparse":
        sparse_mat.eliminate_zeros()
    else:
        pass
    return None


def drop_zeros(sparse_mat: Sparse_Matrix) -> Sparse_Matrix:
    """Remove stored zeros with every library, unlike eliminate_zeros. This may change sparse_mat itself."""
    if selected_splinalg_library == "python-graphblas":
        return sparse_mat.select("!=", 0).new()
    eliminate_zeros(sparse_mat)
    return sparse_mat


def copy(sparse_mat: Sparse_Matrix) -> Sparse_Matrix:
    if selected_splinalg_library == "python-graphblas":
        sparse_mat_copy = sparse_mat.dup()
    elif selected_splinalg_library == "scipy.sparse":
        sparse_mat_copy = sparse_mat.copy()
    else:
        sparse_mat_copy = None
    return sparse_mat_copy


# Arithmetic/algebraic methods
def add(sparse_mat_A: Sparse_Matrix,
        sparse_mat_B: Sparse_Matrix,
        convert_to_coo: bool = True
        ) \
        -> Sparse_Matrix:
    """
    Add two sparse matrices.
    :param sparse_mat_A: first sparse matrix input
    :param sparse_mat_B: second sparse matrix input
    :param convert_to_coo: boolean indicating whether sparse_mat_out should be automatically converted to COOrdinate
        format, default=True
    :return: sparse_mat_out: sum of sparse_matrix_A and sparse_matrix_B
    Notes:
        * sparse_mat_A and sparse_mat_B are assumed to have compatible shapes and dtypes
        * When python-graphblas is the selected sparse linear algebra library, the storage format of the sparse matrix
            is opaque, so the convert_to_coo parameter is not used
    """
    if selected_splinalg_library == "python-graphblas":
        sparse_mat_out = drop_zeros(sparse_mat_A + sparse_mat_B)  # as scipy.sparse does
    elif selected_splinalg_library == "scipy.sparse":
        if sparse_mat_A.format == "csr":
            sparse_mat_Acsx = sparse_mat_A
            if sparse_mat_B.format == "csr":
                sparse_mat_Bcsx = sparse_mat_B
            else:
                sparse_mat_Bcsx = sparse_mat_B.tocsr()
        elif sparse_mat_A.format == "csc":
            sparse_mat_Acsx = sparse_mat_A
            if sparse_mat_B.format == "csc":
                sparse_mat_Bcsx = sparse_mat_B
            else:
                sparse_mat_Bcsx = sparse_mat_B.tocsc()
        else:
            sparse_mat_Acsx = sparse_mat_A.tocsr()
            sparse_mat_Bcsx = sparse_mat_B.tocsr()
        sparse_mat_outcsx = sparse_mat_Acsx + sparse_mat_Bcsx
        if convert_to_coo:
            sparse_mat_out = sparse_mat_outcsx.tocoo()
        else:
            sparse_mat_out = sparse_mat_outcsx
    else:
        sparse_mat_out = None
    return sparse_mat_out


def matmul(sparse_mat_A: Sparse_Matrix,
           sparse_mat_B: Sparse_Matrix,
           convert_to_coo: bool = True
           ) \
        -> Sparse_Matrix:
    """
    Matrix multiply two sparse matrices.
    :param sparse_mat_A: first sparse matrix input
    :param sparse_mat_B: second sparse matrix input
    :param convert_to_coo: boolean indicating whether sparse_mat_out should be automatically converted to COOrdinate
        format, default=True
    :return: sparse_mat_out: matrix product sparse_mat_A @ sparse_mat_B
    Notes:
        * sparse_mat_A and sparse_mat_B are assumed to have compatible shapes and dtypes
        * When python-graphblas is the selected sparse linear algebra library, the storage format of the sparse matrix
            is opaque, so the convert_to_coo parameter is not used
        * When scipy.sparse is the selected sparse linear algebra library and the convert_to_coo parameter is set to
            False, the format of the output sparse_mat_out is CSR (compressed sparse row)
    """
    if selected_splinalg_library == "python-graphblas":
        product = sparse_mat_A @ sparse_mat_B
        if nnz(sparse_mat_A) == 0 or nnz(sparse_mat_B) == 0:
            # SuiteSparse:GraphBLAS 10.5.3 returns a full matrix here if all values of A and B were the same
            sparse_mat_out = gb.Matrix(product.dtype, product.nrows, product.ncols)
        else:
            sparse_mat_out = drop_zeros(product.new())  # as scipy.sparse does
    elif selected_splinalg_library == "scipy.sparse":
        # scipy.sparse multiplies csr @ csr (and would convert a csc factor)
        if sparse_mat_A.format == "csr":
            sparse_mat_Acsr = sparse_mat_A
        else:
            sparse_mat_Acsr = sparse_mat_A.tocsr()
        if sparse_mat_B.format == "csc" or (sparse_mat_B.format == "coo" and not is_mislabeled(sparse_mat_B)):
            sparse_mat_Bcsr = sparse_mat_B.tocsr()
        else:
            sparse_mat_Bcsr = sparse_mat_B.tocsc().tocsr()  # sorts the indices

        sparse_mat_outcsr = sparse_mat_Acsr @ sparse_mat_Bcsr
        if convert_to_coo:
            sparse_mat_out = sparse_mat_outcsr.tocoo()
        else:
            sparse_mat_out = sparse_mat_outcsr
    else:
        sparse_mat_out = None
    return sparse_mat_out


def ewise_mult(sparse_mat_A: Sparse_Matrix, sparse_mat_B: Sparse_Matrix, convert_to_coo: bool = True) -> Sparse_Matrix:
    if selected_splinalg_library == "python-graphblas":
        sparse_mat_out = drop_zeros(sparse_mat_A.ewise_mult(sparse_mat_B).new())  # as scipy.sparse does
    elif selected_splinalg_library == "scipy.sparse":
        sparse_mat_out = sparse_mat_A.multiply(sparse_mat_B)  # would converting to CSR/CSC be better?
    else:
        sparse_mat_out = empty()
    return sparse_mat_out


def scale(sparse_mat: Sparse_Matrix, factor: Union[int, float]) -> Sparse_Matrix:
    """Multiply all entries by the same number."""
    if selected_splinalg_library == "python-graphblas":
        return sparse_mat.apply(gb.binary.times, right=factor).new()
    return sparse_mat.multiply(factor)


def reciprocal(sparse_mat: Sparse_Matrix) -> Sparse_Matrix:
    """Replace all entries by their reciprocals, in place if possible."""
    if selected_splinalg_library == "python-graphblas":
        return sparse_mat.dup(dtype=float).apply(gb.unary.minv).new()
    sparse_mat.data = np.reciprocal(sparse_mat.data.astype(float, copy=False))
    return sparse_mat


def nnz(sparse_mat: Sparse_Matrix) -> int:
    if selected_splinalg_library == "python-graphblas":
        sparse_mat_nnz = sparse_mat.nvals
    elif selected_splinalg_library == "scipy.sparse":
        sparse_mat_nnz = sparse_mat.nnz
    else:
        sparse_mat_nnz = 0
    return sparse_mat_nnz


def sparse_sum(sparse_mat: Sparse_Matrix, dimension: Optional[int] = None) \
        -> Union[np.ndarray, float]:
    if selected_splinalg_library == "python-graphblas":
        if dimension is None:
            sparse_mat_sum = sparse_mat.reduce_scalar(gb.monoid.plus).new().get(0)
        elif dimension == 0:
            sparse_mat_sum = sparse_mat.reduce_columnwise(gb.monoid.plus).new().to_dense(fill_value=0)
        elif dimension == 1:
            sparse_mat_sum = sparse_mat.reduce_rowwise(gb.monoid.plus).new().to_dense(fill_value=0)
        else:
            raise ValueError("Invalid dimension argument.")
    elif selected_splinalg_library == "scipy.sparse":
        sparse_mat_sum = sparse_mat.sum(dimension)
    else:
        sparse_mat_sum = 0
    return sparse_mat_sum


def from_row(values: np.ndarray) -> Sparse_Matrix:
    """Sparse matrix with a single row which has the given values."""
    if selected_splinalg_library == "python-graphblas":
        return from_dense(np.array([values]))
    return init([values])


def logical(sparse_mat: Sparse_Matrix, copy: bool = False) -> Sparse_Matrix:
    if selected_splinalg_library == "python-graphblas":
        sparse_mat_logical = sparse_mat.dup() if copy else sparse_mat
        sparse_mat_logical = sparse_mat_logical.apply(gb.unary.one).new()
    elif selected_splinalg_library == "scipy.sparse":
        sparse_mat_logical = sparse_mat.copy() if copy else sparse_mat
        sparse_mat_logical.data[:] = 1.0
    else:
        sparse_mat_logical = empty()
    return sparse_mat_logical


def transpose(sparse_mat: Sparse_Matrix, copy: bool = False) -> Sparse_Matrix:
    if selected_splinalg_library == "python-graphblas":
        sparse_mat_t = sparse_mat.T.new()
    elif selected_splinalg_library == "scipy.sparse":
        sparse_mat_t = sparse_mat.transpose(copy=copy)
    else:
        sparse_mat_t = empty()
    return sparse_mat_t


def in_order(row: np.ndarray, col: np.ndarray) -> bool:
    """Check whether positions are sorted by row and then by column, without repetitions."""
    if len(row) > 1000 and not in_order(row[:1000], col[:1000]):
        return False  # Usually saves looking at all of them
    later_col = (row[1:] == row[:-1]) & (col[1:] > col[:-1])
    return bool(np.all((row[1:] > row[:-1]) | later_col))


def is_canonical(sparse_mat: Sparse_Matrix) -> bool:
    """
    Check whether converting a scipy.sparse matrix to CSR format and back to COOrdinate format would not change it.
    Notes:
        * This does not rely on the attribute has_canonical_format, since scipy.sparse does not update it when the
            arrays row and col are changed or replaced
        * Converting the format may also convert the dtype
    """
    return (
        selected_splinalg_library == "scipy.sparse"
        and sparse_mat.format == "coo"
        and keeps_dtype(sparse_mat.dtype)
        and in_order(sparse_mat.row, sparse_mat.col)
    )


def is_mislabeled(sparse_mat: Sparse_Matrix) -> bool:
    """Check whether a matrix in COOrdinate format claims to be canonical but is not; scipy.sparse then neither sorts
    its entries nor sums repeated ones when converting it."""
    return (
        selected_splinalg_library == "scipy.sparse"
        and sparse_mat.format == "coo"
        and bool(sparse_mat.has_canonical_format)
        and not is_canonical(sparse_mat)
    )


def coo_canonicalize(sparse_mat: Sparse_Matrix, copy: bool = False) -> Sparse_Matrix:
    if selected_splinalg_library == "python-graphblas":
        # no notion of 'canonical' in python-graphblas, so do nothing
        if copy:
            sparse_mat_can = sparse_mat.dup()
        else:
            sparse_mat_can = sparse_mat
    elif selected_splinalg_library == "scipy.sparse":
        if is_canonical(sparse_mat):
            sparse_mat_can = sparse_mat.copy()
            sparse_mat_can.has_canonical_format = LABELS_CANONICAL
        else:
            sparse_mat_can = sparse_mat.tocsr(copy=copy).tocoo()
    else:
        sparse_mat_can = empty()
    return sparse_mat_can


def sparse_equal(sparse_mat_A: Sparse_Matrix, sparse_mat_B: Sparse_Matrix, rtol: float =1e-05, atol: float =1e-08):
    """Test whether two COO sparse matrices are equal."""
    if selected_splinalg_library == "python-graphblas":
        is_equal = sparse_mat_A.isclose(sparse_mat_B, rel_tol=rtol, abs_tol=atol)
    elif selected_splinalg_library == "scipy.sparse":
        # check if dimensions mismatched
        if sparse_mat_A.shape != sparse_mat_B.shape:
            is_equal = False
        else:
            # convert to csr format as needed
            if sparse_mat_A.format == "csr":
                sparse_mat_Acsr = sparse_mat_A
            else:
                sparse_mat_Acsr = sparse_mat_A.tocsr()
            if sparse_mat_B.format == "csr":
                sparse_mat_Bcsr = sparse_mat_B
            else:
                sparse_mat_Bcsr = sparse_mat_B.tocsr()

            diff = np.abs(sparse_mat_Acsr - sparse_mat_Bcsr)
            diff_max = diff.max() if diff.nnz else 0
            sparse_mat_Acsr_abs_max = np.abs(sparse_mat_Acsr).max() if sparse_mat_Acsr.nnz else 0
            sparse_mat_Bcsr_abs_max = np.abs(sparse_mat_Bcsr).max() if sparse_mat_Bcsr.nnz else 0
            tol = atol + rtol * max(sparse_mat_Acsr_abs_max, sparse_mat_Bcsr_abs_max)
            is_equal = (diff_max <= tol)
    else:
        is_equal = False
    return is_equal


# Getter methods
def get_data(sparse_mat: Sparse_Matrix) -> np.ndarray:
    if selected_splinalg_library == "python-graphblas":
        _, _, sparse_mat_data = sparse_mat.to_coo()
    elif selected_splinalg_library == "scipy.sparse":
        # check if already in coo format and has canonical format
        if sparse_mat.format == "coo" and sparse_mat.has_canonical_format:
            sparse_mat_coo = sparse_mat
        else:
            sparse_mat_coo = coo_canonicalize(sparse_mat)
        sparse_mat_data = sparse_mat_coo.data
    else:
        sparse_mat_data = np.array([])
    return sparse_mat_data


def get_dtype(sparse_mat: Sparse_Matrix) -> Union[np.dtype, type(float), type(int), None]:
    if selected_splinalg_library == "python-graphblas":
        sparse_mat_dtype = sparse_mat.dtype
    elif selected_splinalg_library == "scipy.sparse":
        sparse_mat_dtype = sparse_mat.dtype
    else:
        sparse_mat_dtype = None
    return sparse_mat_dtype


def get_shape(sparse_mat: Sparse_Matrix) -> Tuple[int, int]:
    if selected_splinalg_library == "python-graphblas":
        sparse_mat_shape = sparse_mat.shape
    elif selected_splinalg_library == "scipy.sparse":
        sparse_mat_shape = sparse_mat.shape
    else:
        sparse_mat_shape = (0, 0)
    return sparse_mat_shape


def get_coo_params(sparse_mat: Sparse_Matrix) \
        -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if selected_splinalg_library == "python-graphblas":
        row, col, data = sparse_mat.to_coo()
        # GraphBLAS uses uint64, and numpy turns a mix of uint64 and int64 into float64
        row, col = row.astype(np.int64), col.astype(np.int64)
    elif selected_splinalg_library == "scipy.sparse":
        # check if already in coo format and if not make a copy in coo format
        sparse_mat_coo = coo_canonicalize(sparse_mat, copy=True)
        data, row, col = sparse_mat_coo.data, sparse_mat_coo.row, sparse_mat_coo.col
    else:
        data, row, col = np.array([]), np.array([]), np.array([])
    return row, col, data


def get_csr_params(sparse_mat: Sparse_Matrix) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if selected_splinalg_library == "python-graphblas":
        indptr, indices, data = sparse_mat.to_csr()
    elif selected_splinalg_library == "scipy.sparse":
        # check if already in csr format and if not make a copy in csr format
        if sparse_mat.format == "csr":
            sparse_mat_csr = sparse_mat
        else:
            sparse_mat_csr = sparse_mat.tocsr()
        data, indices, indptr = sparse_mat_csr.data, sparse_mat_csr.indices, sparse_mat_csr.indptr
    else:
        return np.array([]), np.array([]), np.array([])
    return data, indices, indptr


# Data extraction and manipulation methods
def get_csc_params(sparse_mat: Sparse_Matrix) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if selected_splinalg_library == "python-graphblas":
        indptr, indices, data = sparse_mat.to_csc()
    elif selected_splinalg_library == "scipy.sparse":
        # check if already in csr format and if not make a copy in csr format
        if sparse_mat.format == "csc":
            sparse_mat_csc = sparse_mat
        else:
            sparse_mat_csc = sparse_mat.tocsc()
        data, indices, indptr = sparse_mat_csc.data, sparse_mat_csc.indices, sparse_mat_csc.indptr
    else:
        return np.array([]), np.array([]), np.array([])
    return data, indices, indptr


def _to_indices(selection: Union[list, np.array]) -> np.ndarray:
    """Turn a selection of rows or columns into integers, also if it is Boolean or empty."""
    selection = np.asarray(selection)
    if selection.dtype == bool:
        return np.flatnonzero(selection)
    return selection.astype(np.int64) if len(selection) == 0 else selection


def getitem_rows(sparse_mat: Sparse_Matrix, sub_row: Union[list, np.array]) -> Sparse_Matrix:
    if selected_splinalg_library == "python-graphblas":
        sub_row = _to_indices(sub_row)
        sparse_mat_sub = sparse_mat[sub_row, :].new()
    elif selected_splinalg_library == "scipy.sparse":
        if sparse_mat.format == "csr":
            sparse_mat_csr = sparse_mat
        else:
            sparse_mat_csr = sparse_mat.tocsr()
        sparse_mat_sub_csr = sparse_mat_csr[sub_row, :]
        sparse_mat_sub = sparse_mat_sub_csr.tocoo()
    else:
        sparse_mat_sub = empty()
    return sparse_mat_sub


def getitem_cols(sparse_mat: Sparse_Matrix, sub_col: Union[list, np.array]) -> Sparse_Matrix:
    if selected_splinalg_library == "python-graphblas":
        sub_col = _to_indices(sub_col)
        sparse_mat_sub = sparse_mat[:, sub_col].new()
    elif selected_splinalg_library == "scipy.sparse":
        if sparse_mat.format == "csc":
            sparse_mat_csc = sparse_mat
        else:
            sparse_mat_csc = sparse_mat.tocsc()
        sparse_mat_sub_csc = sparse_mat_csc[:, sub_col]
        sparse_mat_sub = sparse_mat_sub_csc.tocoo()
    else:
        sparse_mat_sub = empty()
    return sparse_mat_sub


def extract(sparse_mat: Sparse_Matrix, sub_row: Union[list, np.array], sub_col: Union[list, np.array]) -> Sparse_Matrix:
    """
    Select rows and columns by their indices; same as getitem_rows, getitem_cols and coo_canonicalize in turn.
    """
    if selected_splinalg_library == "scipy.sparse":
        sparse_mat_sub = _extract_coo(sparse_mat, np.asarray(sub_row), np.asarray(sub_col))
        if sparse_mat_sub is not None:
            return sparse_mat_sub
    return coo_canonicalize(getitem_cols(getitem_rows(sparse_mat, sub_row), sub_col))


def _extract_coo(sparse_mat: Sparse_Matrix, sub_row: np.ndarray, sub_col: np.ndarray) -> Optional[Sparse_Matrix]:
    """Implements extract without converting all of sparse_mat to other formats. Returns None if it is not possible."""
    if sparse_mat.format != "coo" or sparse_mat.nnz == 0 or not keeps_dtype(sparse_mat.dtype):
        return None
    keep, coords, keeps_order = None, [], True
    for axis, (indices, sub) in enumerate(((sparse_mat.row, sub_row), (sparse_mat.col, sub_col))):
        size = sparse_mat.shape[axis]
        if len(sub) == 0 or sub.dtype.kind != "i" or sub.min() < 0 or sub.max() >= size:
            return None
        increasing = bool(np.all(sub[:-1] < sub[1:]))
        if increasing and len(sub) == size:
            coords.append(indices if keep is None else indices[keep])  # Selects everything
            continue
        if not increasing and len(np.unique(sub)) != len(sub):
            return None
        if not increasing and is_mislabeled(sparse_mat):
            return None
        keeps_order = keeps_order and increasing

        if axis == 0 and 32 * len(sub) < len(indices) and np.all(indices[:-1] <= indices[1:]):
            # Few rows of a matrix whose entries are sorted by row: look up where they start and end
            starts, stops = np.searchsorted(indices, sub), np.searchsorted(indices, sub, side="right")
            counts = stops - starts
            new_indices = np.repeat(np.arange(len(sub)), counts)
            keep = np.arange(len(new_indices)) + np.repeat(starts - (np.cumsum(counts) - counts), counts)
            coords.append(new_indices.astype(indices.dtype))
            continue

        new_index = np.full(size, -1, dtype=indices.dtype)
        new_index[sub] = np.arange(len(sub))
        new_indices = new_index[indices if keep is None else indices[keep]]
        found = np.flatnonzero(new_indices >= 0)
        coords = [previous[found] for previous in coords]
        coords.append(new_indices[found])
        keep = found if keep is None else keep[found]

    data = sparse_mat.data if keep is None else sparse_mat.data[keep]
    selected = scisparse.coo_array((data, tuple(coords)), shape=(len(sub_row), len(sub_col)), copy=keep is None)
    if keeps_order and in_order(*coords):
        selected.has_canonical_format = LABELS_CANONICAL
        return selected
    if sparse_mat.has_canonical_format and keeps_order:
        return None  # The label is wrong, so scipy.sparse would not sort the entries nor sum repeated ones
    canonical = selected.tocsr().tocoo()
    return canonical if canonical.nnz == selected.nnz else None  # Leave the summing of duplicates to scipy.sparse


def condense(sparse_mat: Sparse_Matrix) -> Tuple[Sparse_Matrix, np.ndarray, np.ndarray]:
    """
    Remove empty rows and columns.
    :param sparse_mat: input sparse matrix
    :return: sparse_mat_out, good_rows, good_cols: sparse matrix without empty rows and columns, and Boolean arrays
        indicating the rows and columns which are kept
    Notes:
        * When scipy.sparse is the selected sparse linear algebra library, sparse_mat_out is in COOrdinate format and
            sorted by column and then by row
    """
    if (
        selected_splinalg_library == "scipy.sparse"
        and (sparse_mat.format in ("coo", "csr") or (sparse_mat.format == "csc" and sparse_mat.has_canonical_format))
        and sparse_mat.nnz > 0
        and not is_mislabeled(sparse_mat)
    ):
        sparse_mat_csc = sparse_mat.tocsc()
        if sparse_mat_csc.nnz == sparse_mat.nnz:
            good_rows = np.zeros(sparse_mat.shape[0], dtype=bool)
            good_rows[sparse_mat_csc.indices] = True
            good_cols = sparse_mat_csc.indptr[:-1] < sparse_mat_csc.indptr[1:]
            row, data = sparse_mat_csc.indices, sparse_mat_csc.data
            if not good_rows.all():
                row = (np.cumsum(good_rows, dtype=row.dtype) - 1)[row]
            counts = np.diff(sparse_mat_csc.indptr)[good_cols]
            col = np.repeat(np.arange(len(counts), dtype=row.dtype), counts)
            shape = (int(np.count_nonzero(good_rows)), len(counts))
            return scisparse.coo_array((data, (row, col)), shape=shape), good_rows, good_cols

    _, _, row_indptr = get_csr_params(sparse_mat)
    good_rows = (row_indptr[:-1] < row_indptr[1:])
    sparse_mat_out = getitem_rows(sparse_mat, good_rows)
    _, _, col_indptr = get_csc_params(sparse_mat_out)
    good_cols = (col_indptr[:-1] < col_indptr[1:])
    return getitem_cols(sparse_mat_out, good_cols), good_rows, good_cols


def is_clean(sparse_mat: Sparse_Matrix) -> bool:
    """
    Check whether a sparse matrix certainly has no explicit zeros, repeated entries, or empty rows and columns.
    """
    if selected_splinalg_library != "scipy.sparse" or sparse_mat.format != "coo" or not sparse_mat.data.all():
        return False
    row, col = sparse_mat.row, sparse_mat.col
    for size, indices in zip(sparse_mat.shape, (row, col)):
        used = np.zeros(size, dtype=bool)
        used[indices] = True
        if not used.all():
            return False
    if is_canonical(sparse_mat):
        return True
    if sparse_mat.has_canonical_format:
        return False  # The label is wrong
    # Otherwise only recognize the order in which condense leaves the entries
    later_row = (col[1:] == col[:-1]) & (row[1:] > row[:-1])
    return bool(np.all((col[1:] > col[:-1]) | later_row))


def reindex(sparse_mat: Sparse_Matrix, row_index: np.ndarray, col_index: np.ndarray, shape: Tuple[int, int],
            dtype: Optional[Union[np.dtype, type[float], type[int]]] = None, by_column: bool = False) -> Sparse_Matrix:
    """
    Move entries to other rows and columns, where row i becomes row row_index[i] and column j column col_index[j].
    :param row_index: strictly increasing numpy array of integers
    :param col_index: strictly increasing numpy array of integers
    :param shape: 2-tuple of integers indicating the shape of the output
    :param dtype: Optional dtype of the output
    :param by_column: Optional boolean asking for an output that can be condensed quickly (if possible)
    """
    if selected_splinalg_library == "scipy.sparse" and sparse_mat.format == "coo":
        coords = (row_index[sparse_mat.row], col_index[sparse_mat.col])
        moved = scisparse.coo_array((sparse_mat.data, coords), shape=shape, dtype=dtype)
        moved.has_canonical_format = in_order(*coords)  # Otherwise tocsr sorts the entries and sums repeated ones
        return moved.tocsc() if by_column and moved.has_canonical_format else moved.tocsr()
    row, col, data = get_coo_params(sparse_mat)
    return from_coo(row_index[row], col_index[col], data, shape=shape, dtype=dtype)


def getvalue(sparse_mat: Sparse_Matrix, row_index: int, col_index: int):
    if selected_splinalg_library == "python-graphblas":
        value = sparse_mat.get(row_index, col_index)
    elif selected_splinalg_library == "scipy.sparse":
        sparse_mat_csr = sparse_mat.tocsr()
        value = sparse_mat_csr[row_index, col_index]
    else:
        value = 0
    return value


def update_data(sparse_mat: Sparse_Matrix, new_data: np.array) -> Sparse_Matrix:
    """
    Replace existing data of a sparse matrix with new data.
    :param sparse_mat: input sparse matrix whose data is to be replaced
    :param new_data: new data numpy array replacing sparse_mat's initial data numpy array
    :return: sparse_mat_out:
    Notes:
        * sparse_mat is assumed to be in canonical form, so that, e.g., when it is of COO format and its data is
        extracted the values are sorted first by row and then by column
            - Python-GraphBLAS appears to always be in canonical form
            - scipy.sparse cannot be assumed to be in canonical form but does track it with a 'has_canonical_format'
                attribute
        * new_data parameter is assumed to line up perfectly with the extracted data array; e.g., if sparse_mat is
            stored in COO or CSR format then new_data is assumed to be sorted first by row and then by column, while
            if sparse_mat is stored in CSC format then new_data is assumed to be sorted first by column and then by row
        * dtype conversions are not specifically taken into account (though perhaps the selected sparse linear algebra
            library might take care of that itself)
    """
    if selected_splinalg_library == "python-graphblas":
        row, col, data = get_coo_params(sparse_mat)
        assert np.size(data) == np.size(new_data)
        sparse_mat_out = from_coo(row, col, new_data, shape=get_shape(sparse_mat))
    elif selected_splinalg_library == "scipy.sparse":
        sparse_mat_format = sparse_mat.format
        sparse_mat_out = coo_canonicalize(sparse_mat)
        assert np.size(sparse_mat_out.data) == np.size(new_data)
        sparse_mat_out.data = new_data
        sparse_mat_out = sparse_mat_out.asformat(sparse_mat_format)
    else:
        sparse_mat_out = empty()
    return sparse_mat_out
