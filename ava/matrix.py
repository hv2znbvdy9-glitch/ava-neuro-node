"""Modular matrix polynomial reference operations."""

from collections.abc import Sequence

G15_DIMENSION = 15
G15_MODULUS = 65_521
Matrix = tuple[tuple[int, ...], ...]


def _validate_matrix(matrix: Sequence[Sequence[int]], modulus: int) -> Matrix:
    if not isinstance(modulus, int) or isinstance(modulus, bool) or modulus < 2:
        raise ValueError("modulus must be an integer greater than one")
    if not isinstance(matrix, Sequence) or isinstance(matrix, (str, bytes)) or not matrix:
        raise ValueError("matrix must be a non-empty sequence of rows")

    rows = []
    width = None
    for row in matrix:
        if not isinstance(row, Sequence) or isinstance(row, (str, bytes)) or not row:
            raise ValueError("matrix rows must be non-empty sequences")
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise ValueError("matrix must be rectangular")
        if any(not isinstance(value, int) or isinstance(value, bool) for value in row):
            raise ValueError("matrix entries must be integers")
        rows.append(tuple(value % modulus for value in row))
    return tuple(rows)


def _multiply(left: Matrix, right: Matrix, modulus: int) -> Matrix:
    if len(left[0]) != len(right):
        raise ValueError("matrix dimensions are incompatible")
    return tuple(
        tuple(
            sum(left[i][k] * right[k][j] for k in range(len(right))) % modulus
            for j in range(len(right[0]))
        )
        for i in range(len(left))
    )


def evaluate_matrix_polynomial(
    coefficients: Sequence[int],
    matrix: Sequence[Sequence[int]],
    modulus: int = G15_MODULUS,
) -> Matrix:
    """Evaluate c₀I + c₁A + … + cₙAⁿ over integers modulo ``modulus``."""
    validated = _validate_matrix(matrix, modulus)
    if len(validated) != len(validated[0]):
        raise ValueError("matrix polynomial evaluation requires a square matrix")
    if not isinstance(coefficients, Sequence) or isinstance(coefficients, (str, bytes)):
        raise ValueError("coefficients must be a sequence of integers")
    if not coefficients or any(
        not isinstance(value, int) or isinstance(value, bool) for value in coefficients
    ):
        raise ValueError("coefficients must be a non-empty sequence of integers")

    size = len(validated)
    result = tuple(tuple(0 for _ in range(size)) for _ in range(size))
    identity = tuple(
        tuple(1 if row == column else 0 for column in range(size))
        for row in range(size)
    )
    for coefficient in reversed(coefficients):
        result = _multiply(result, validated, modulus)
        result = tuple(
            tuple(
                (result[row][column] + coefficient * identity[row][column]) % modulus
                for column in range(size)
            )
            for row in range(size)
        )
    return result
