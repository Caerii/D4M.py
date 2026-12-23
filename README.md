# Python D4M

**This is a fork of [Accla/D4M.py](https://github.com/Accla/D4M.py) that makes associative arrays faster and keeps their results the same.**
D4M.py is the work of its original authors, whose description, documentation and citation follow below.
The licence is unchanged: GPL-2.0, see [COPYING.txt](COPYING.txt) and [COPYRIGHT.txt](COPYRIGHT.txt).

## About this fork

### Compatibility

The fork starts from commit `242b57b` of the original and is meant to be a drop-in replacement for it.
The [comparison test](test/test_against_original.py) runs the same operations on many small random arrays in both versions.
Keys, values, types, stored order, errors and warnings all have to be identical.
GitHub Actions runs it with a small number of seeds on every push to `master`. To run it yourself:
```
pip install numpy scipy matplotlib py4j pytest python-graphblas
git worktree add ../d4m-original 242b57b
D4M_ORIGINAL=../d4m-original python -m pytest test/test_against_original.py
```
This uses 400 seeds and takes several minutes; set `D4M_ORIGINAL_SEEDS` to a smaller number for a quicker check.

There are three intended differences:
- Selecting rows and columns no longer prints debugging output.
- `python-graphblas` is only needed for the experimental GraphBLAS backend.
- `matplotlib` is only loaded when something is plotted.

The comparison covers the default SciPy backend, not the GraphBLAS backend or the database connection.
It has been run with numpy 2.5.5 and scipy 1.18.1 on Python 3.12, and with numpy 1.26.4 and scipy 1.11.4 on Python 3.10.

### Speed

Median time in milliseconds for the original and for this fork:

| Operation | 100,000 entries | | 1,000,000 entries | |
|---|---|---|---|---|
| Build, string keys | 490 → 48 | 10x | 9224 → 648 | 14x |
| Build, string values | 602 → 56 | 11x | 10255 → 932 | 11x |
| Select one row | 3.4 → 1.8 | 1.9x | 34 → 7.4 | 4.6x |
| Select rows by prefix | 28 → 1.9 | 15x | 385 → 19 | 21x |
| Transpose | 3.7 → 1.9 | 1.9x | 55 → 31 | 1.8x |
| Add | 107 → 24 | 4.5x | 1206 → 397 | 3.0x |
| Add, string values | 1053 → 156 | 6.8x | 18206 → 2322 | 7.8x |
| Element-wise multiply | 97 → 20 | 4.8x | 1283 → 226 | 5.7x |
| Matrix multiply | 119 → 29 | 4.1x | 1425 → 282 | 5.1x |
| Sum down columns | 6.7 → 2.4 | 2.8x | 37 → 14 | 2.6x |
| Compare with a number | 4359 → 8.5 | 514x | 50927 → 105 | 486x |

Measured at commit `4898b01` on an Intel Core i7-10700KF with Windows 11, Python 3.12.0, numpy 2.5.5 and scipy 1.18.1.
The machine was busy with other work, so the two versions took turns; expect other absolute times elsewhere.
The debugging output was removed from the original for this table, because printing would make its selections look even slower.
Gains are smaller for small arrays: with 1,000 entries they started at 1.2x.

To run the benchmark, with the original checked out as above:
```
python benchmarks/bench.py ../d4m-original . --sizes 1000 10000 100000 --rounds 3
```
It prints the median and the worst time of each operation, and reports if the two versions computed different results.
This runs the original as it is, including its debugging output, so the gains for selections come out larger than in the table.

## About D4M.py

D4M.py is a module for Python that allows unstructured data to be represented as triples in sparse matrics (Associative Arrays) and can be manipulated using standard linear algebraic operations.
Using D4M it is possible to construct advanced analytics with just a few lines of code.
D4M was initially developed in MATLAB by Dr Jeremy Kepner and his team at Lincoln Laboratory. 
The goal is to implement D4M in a native Python method.

The D4M Project Page: <https://d4m.mit.edu/>

Current Status: Many of the functionalities of cores D4M have been implemented, and basic Accumulo/Graphulo connection capabilities exist.

## Documentation

- See below for installation brief use instructions.
- For examples of more extensive use, see the examples.
- The MATLAB D4M distribution contains an eight lecture course in its documentation (<https://github.com/Accla/d4m> in d4m/docs). Many of the examples from this course have been translated to Python and the concepts are relevant to both the MATLAB and Python versions, and so this course could serve as an introduction to D4M.py as well.
- When citing D4M in puplications, please use:
  - [Kepner et al, ICASSP 2012] Dynamic Distributed Dimensional Data Model (D4M) Database and Computation System, J. Kepner, W. Arcand, W. Bergeron, N. Bliss, R. Bond, C. Byun, G. Condon, K. Gregson, M. Hubbell, J. Kurz, A. McCabe, P. Michaleas, A. Prout, A. Reuther, A. Rosa & C. Yee, ICASSP (International Conference on Acoustics, Speech, and Signal Processing), Special session on Signal and Information Processing for "Big Data" (organizers: Bliss & Wolfe), March 25-30, 2012, Kyoto, Japan
  
## Requirements

D4M.py is written and tested to work with Python 3.6 through 3.9 . It makes use of
- Scipy.sparse (for sparse matrix support)
- Numpy (for working with scipy)
- Py4J (for handling database connectivity)

## Installation

You can clone D4M.py and in the D4M directory run 
```
python setup.py install
```
from the command line.

## Basic Use

Start by importing the D4M.py package:
```python
import D4M.assoc
```

Associative Arrays can be constructed from strings, arrays of strings, scalars, and arrays of numbers as row keys, column keys, and values:
```python
row = "a,a,a,a,a,a,a,aa,aaa,b,bb,bbb,a,aa,aaa,b,bb,bbb,"
column = "a,aa,aaa,b,bb,bbb,a,a,a,a,a,a,a,aa,aaa,b,bb,bbb,"
values = "a-a,a-aa,a-aaa,a-b,a-bb,a-bbb,a-a,aa-a,aaa-a,b-a,bb-a,bbb-a,a-a,aa-aa,aaa-aaa,b-b,bb-bb,bbb-bbb,"

A = D4M.assoc.Assoc(row, column, values)
```

You can get particular rows and columns of associative arrays by using row and column indexing, as well as get the entries where the values satisfy some condition.
```python
Ar = A["a,b,", :] # Select sub-associative array of A consisting only of rows "a" and "b"
Ac = A[:, "a,b,"] # Select sub-associative array of A consisting only of columns 'a' and "b"
Av = A > "b"      # 0,1-valued associative array corresponding to entries of A with value > "b"
```

Associative Arrays support a variety of mathematical operations, including addition, subtraction, matrix multiplication, element-wise multiplication/division, summing across rows/columns, and more.
```python
A + B         # Associative array addition
A - B         # Associative array difference
A * B         # Associative array multiplication
A.multiply(B) # Associative array element-wise multiplication
A.divide(B)   # Associative array element-wise division
A.sum()       # Sum over entire associative array
A.sum(0)      # Sum down columns of associative array
A.sum(1)      # Sum across rows of associative array
```

To support commonly used queries and operations, the D4M.util submodule contains additional utilities for working with D4M.assoc and D4M.db. Some example uses:
```python
import D4M.util

D4M.util.startswith("a,")       # Callable which, applied to a sequence of strings, returns indices of those starting with "a"
D4M.util.contains("a,")         # Callable which, applied to a sequence of strings, returns indices of those containing "a"
D4M.util.to_db_string("a,b,c,") # Properly formatted string for Accumuldo DB queries
```

For more exmaples of how you can use D4M.py, check out the examples in the examples directory, including some examples with real datasets. 

## Database Use

Use of the database connection capabilities requires Graphulo. Graphulo is available on this page: <https://github.com/Accla/graphulo.> To use, start by importing the D4M.db submodule:
```python
import D4M.db
```

D4M.py relies on the Py4J package to call the Graphulo functions that enable database communication. The main setup command is `D4M.db.dbsetup(instance, **config_params)`, which returns a `D4M.db.DbServer` object containing configuration data for the indicated Accumulo instance as well as starting the JVM. 
- `instance` is the name of the Accumulo instance being connected to.
- `config_params` includes optional parameters:
  - `py4j_path`, `accumulo_path`, and `graphulo_path` are paths to the Py4J, Accumulo, and Graphulo JARs, respectively; the default paths use the packaged instances of these JARs, found in /D4M/jars/. 
  - `config` is a path to the Accumulo instance's configuration info, either a directory or a file. 
    If a directory, then the username is assumed to be 'AccumuloUser' and the password and hostname are found in files [config]/databases/[instance]/accumulo_user_password.txt and [config]/databases/[instance]/dnsname, respectively. 
    If a file, it is assumed to have lines of the form "instance=*actual instance name*", "hostname=*actual hostname*", "username=*actual username*", and "password=*actual password*". The default is for MIT Supercloud.
  - `force_restart` is a Boolean indicating whether the JVM should be restarted even if an existing one can be found. (Default is False.)
  - `die_on_exit` is a Boolean indicating whether the JVM should be shutdown when Python is closed. (Default is True.)

The main D4M.db commands:

```python
DB = D4M.db.dbsetup("test-db")  # Create DbServer object to connect to "test-db" Accumulo instance

Db.ls() # Print out names of tables currently in "test-db"

# Create DbTable binding to table "test" in "test-db" 
# or create table "test" in "test-db" and bind to it if no such table exists
test_table = D4M.db.get_index(DB, "test")   

# Create DbTablePair binding to tables "testpair" and "testpairT" in "test-db"
# or create tables "testpair" and/or "testpairT" in "test-db" and bind to them if no such table(s) exist
test_table_pair = D4M.db.get_index(DB, "testpair", "testpairT")

# Create DbTable which iterates through test_table one hundred entries at a time
test_iter = D4M.db.get_iterator(test_table, 100)

# Insert triples ('a', 'A', 'aA'), ('b', 'A', 'bA'), and ('b', 'B', 'bB') into table "test"
D4M.db.put_triple(test_table, "a,b,b,", "A,A,B,", "aA,bA,bB,")  # Method 1
test_table.put_triple("a,b,b,", "A,A,B,", "aA,bA,bB,")          # Method 2

# Insert triples ('a', 'A', 'aA'), ('b', 'A', 'bA'), and ('b', 'B', 'bB') into table "testpair"
# and ('A', 'a', 'aA'), ('A', 'b', 'bA'), and ('B', 'b', 'bB') into table "testpairT"
D4M.db.put_triple(test_table_pair, "a,b,b,", "A,A,B,", "aA,bA,bB,") # Method 1
test_table_pair.put_triple("a,b,b,", "A,A,B,", "aA,bA,bB,")         # Method 2

# Query tables
A = D4M.db.get_index(test_table)                  # Output table "test" as a D4M.assoc.Assoc
B = D4M.db.get_index(test_table, "a,", ":")       # Output row "a" of table "test" as a D4M.assoc.Assoc
C = D4M.db.get_index(test_table_pair, "a,", ":")  # Output row "a" of table "testpair" as a D4M.assoc.Assoc
D = D4M.db.get_index(test_table_pair, ":", "A,")  # Output row "A" of table "testpairT" as a D4M.assoc.Assoc
E = D4M.db.get_index(test_iter)                   # Output first hundred entries of table "test" as a D4M.assoc.Assoc
F = D4M.db.get_index(test_iter)                   # Output second hundred entries of table "test" as a D4M.assoc.Assoc

# Delete tables
D4M.db.delete_table(DB, test_table)                   # Delete table "test" from "test-db" after confirm
D4M.db.delete_table(DB, test_table, force=True)       # Delete table "test" from "test-db" without confirm
D4M.db.delete_table(DB, test_table_pair)              # Delete tables "testpair", "testpairT" from "test-db" after confirm
D4M.db.delete_table(DB, test_table_pair, force=True)  # Delete tables "testpair", "testpairT" from "test-db" without confirm
D4M.db.delete_all(DB)                                 # Delete all non-default tables from "test-db" after confirm
D4M.db.delete_all(DB, force=True)                     # Delete all non-default tables from "test-db" without confirm
```

## Testing

***Note***
Various parts of this implementation have been completed and compared with the original matlab in performance. In the examples/Scaling subfolder, this implementation has achieved performance on par with the Julia and MATLAB implementations of D4M. The HPEC 2022 article ["Python Implementaiton of the Dynamic Distributed Dimensional Data Model"](https://arxiv.org/abs/2209.00602) shows performance and analysis comparisons.

The associative array and utility submodules can be tested for correctness by running the command "pytest" in the D4M/test subdirectory. The database submodule can be included in this testing by renaming the file "\_test_db.py" to "test_db.py"; custom configuration info for py4j, Graphulo, Accumulo, and path to Accumulo instances may be included in "test_db_config.txt" for use when running tests.

The core non-database test suite can also run in a Podman container that builds
SuiteSparse:GraphBLAS v10.5.2 from its upstream GitHub release:
```
scripts/test-container.sh test/test_util.py test/test_assoc.py test/test_sparse.py
```
The default backend is SciPy. Set `D4M_SPARSE_BACKEND=python-graphblas` to run
the experimental GraphBLAS backend.

The container runner reports Python coverage for `D4M` in the terminal.
The terminal report and the **Container tests** job summary in GitHub Actions
show per-file coverage, uncovered line ranges, and the overall percentage.
