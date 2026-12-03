# cqlib_qml/encoder/ZZFeature.py
"""
ZZFeatureMap style encoder.

This encoder implements the ZZFeatureMap encoding, which encodes features
as phases in RZ gates and creates entanglement using RZZ gates between
qubits. It's inspired by the feature maps used in quantum kernel methods.

References:
    - Havlíček, V., et al. (2019). "Supervised learning with quantum-enhanced
      feature spaces." Nature.

Examples:
    >>> from cqlib_qml.encoder import ZZFeatureEncoder
    >>> import numpy as np
    >>>
    >>> # Linear entanglement
    >>> encoder = ZZFeatureEncoder(n_repeats=2, entanglement="linear")
    >>> data = np.array([0.5, 0.3, 0.7])
    >>> circuits = encoder(data)
    >>>
    >>> # Full entanglement
    >>> encoder = ZZFeatureEncoder(n_repeats=1, entanglement="full")
    >>> circuits = encoder(data)
"""

from __future__ import annotations

import numpy as np
from typing import List, TYPE_CHECKING
from cqlib.circuit import Circuit, Parameter

if TYPE_CHECKING:
    from cqlib_qml.ansatz import Ansatz


class ZZFeatureEncoder:
    """
    ZZFeatureMap style encoder with entanglement.

    Encodes features by:
        1. Applying Hadamard gates to all qubits
        2. Encoding features as RZ rotations (2π * feature)
        3. Creating entanglement with RZZ gates

    Args:
        n_repeats (int): Nonnegative number of encoding layers. Python and
            NumPy integers are accepted, excluding booleans. Zero produces
            empty numerical circuits; to_ansatz requires a positive value.
            Defaults to 2.
        entanglement (str): Entanglement pattern.
            Options: "linear", "full", "circular".
            Defaults to "linear".

    Attributes:
        _n_repeats (int): Number of repetitions.
        _entanglement (str): Entanglement pattern.

    Raises:
        TypeError: If n_repeats is not an integer or is a boolean.
        ValueError: If n_repeats is negative or entanglement is unsupported.

    Examples:
        >>> # Linear entanglement: nearest-neighbor connections
        >>> encoder = ZZFeatureEncoder(n_repeats=3, entanglement="linear")
        >>>
        >>> # Full entanglement: all-to-all connections
        >>> encoder = ZZFeatureEncoder(n_repeats=1, entanglement="full")
        >>>
        >>> # Circular entanglement: ring topology
        >>> encoder = ZZFeatureEncoder(n_repeats=2, entanglement="circular")
    """

    __ENTANGLEMENT = ["linear", "full", "circular"]

    def __init__(
        self,
        n_repeats: int = 2,
        entanglement: str = "linear",
    ):
        """
        Initialize a ZZFeatureEncoder instance.

        Args:
            n_repeats (int): Nonnegative integer repetitions, excluding booleans.
                Zero produces empty numerical circuits; to_ansatz requires
                a positive value. Defaults to 2.
            entanglement (str): Entanglement pattern. Defaults to "linear".

        Raises:
            TypeError: If n_repeats is not an integer or is a boolean.
            ValueError: If n_repeats is negative or entanglement is unsupported.
        """
        if entanglement not in ZZFeatureEncoder.__ENTANGLEMENT:
            raise ValueError(
                f"ZZFeatureMap only supports three entanglements: "
                f"'linear', 'full', and 'circular', got '{entanglement}'."
            )
        if isinstance(n_repeats, (bool, np.bool_)) or not isinstance(n_repeats, (int, np.integer)):
            raise TypeError("n_repeats must be a nonnegative integer")
        if n_repeats < 0:
            raise ValueError("n_repeats must be a nonnegative integer")
        self._n_repeats = int(n_repeats)
        self._entanglement = entanglement

    def _get_entanglement_pairs(self, n_qubits: int) -> List[tuple]:
        """
        Get qubit pairs for entanglement based on the pattern.

        Args:
            n_qubits (int): Number of qubits.

        Returns:
            List[tuple]: List of (i, j) qubit pairs.

        Examples:
            >>> encoder = ZZFeatureEncoder(entanglement="linear")
            >>> pairs = encoder._get_entanglement_pairs(4)
            >>> print(pairs)
            [(0, 1), (1, 2), (2, 3)]
        """
        pairs = []
        if self._entanglement == "linear":
            for i in range(n_qubits - 1):
                pairs.append((i, i + 1))
        elif self._entanglement == "circular":
            for i in range(n_qubits - 1):
                pairs.append((i, i + 1))
            if n_qubits > 1:
                pairs.append((n_qubits - 1, 0))
        elif self._entanglement == "full":
            for i in range(n_qubits):
                for j in range(i + 1, n_qubits):
                    pairs.append((i, j))
        return pairs

    def to_ansatz(self, ansatz: Ansatz, *, num_features: int,
                  input_prefix: str = "x") -> Ansatz:
        """Prepend symbolic ZZ encoding to an independent base Ansatz.

        One feature per source qubit is required. Features keep numeric order
        as ``{input_prefix}_0, ...``; repeated gates share the same symbols.
        This entry requires positive integer repetitions and follows the same
        ownership, weight and qubit-position contract as AngleEncoder.to_ansatz.
        Numerical ``encoder(data)`` behavior is unchanged.

        Args:
            ansatz: Source training circuit, without existing input roles.
            num_features: Positive feature count equal to the source width.
            input_prefix: Identifier prefix for generated input symbols.

        Returns:
            Ansatz: Owned encoding-plus-training circuit with explicit roles.

        Raises:
            TypeError: Argument types or the differentiator are unsupported.
            ValueError: Repetitions, width, roles, qubit IDs or names are invalid.
        """
        from ._symbolic import compose_encoding, positive_integer

        num_features = positive_integer(num_features, "num_features")
        positive_integer(self._n_repeats, "n_repeats")
        return compose_encoding(ansatz, num_features=num_features, num_qubits=num_features,
                                input_prefix=input_prefix, build=self._build_symbolic)

    def _build_symbolic(self, names):
        circuit = Circuit(len(names))
        values = [Parameter(name) for name in names]
        for _ in range(int(self._n_repeats)):
            for i in range(len(names)):
                circuit.h(i)
            for i, value in enumerate(values):
                circuit.rz(i, 2 * np.pi * value)
            for i, j in self._get_entanglement_pairs(len(names)):
                circuit.pauli_rzz(i, j, (np.pi - values[i]) * (np.pi - values[j]))
        return circuit

    def __call__(self, data: np.ndarray) -> List[Circuit]:
        """
        Encode data using ZZFeatureMap style.

        Args:
            data (np.ndarray): Input data of shape (n_samples, n_features).
                Should match n_qubits. Features must be real-valued.

        Returns:
            List[Circuit]: List of circuits with ZZFeatureMap encoding.

        Raises:
            ValueError: Features are complex, even if their imaginary parts are zero.

        Examples:
            >>> # Single sample
            >>> circuits = encoder(np.array([0.5, 0.3, 0.7]))
            >>>
            >>> # Multiple samples
            >>> data = np.array([[0.5, 0.3], [0.7, 0.2]])
            >>> circuits = encoder(data)
        """
        if np.iscomplexobj(data) or (
            isinstance(data, np.ndarray) and data.dtype.kind == "O"
            and any(np.iscomplexobj(value) for value in data.flat)
        ):
            raise ValueError("ZZ encoding requires real-valued features; complex inputs are not supported.")
        data = np.array([data]) if data.ndim == 1 else data
        n_qubits = len(data) if data.ndim == 1 else data.shape[1]
        enc_cirs = []
        for vec in data:
            circuit = Circuit(n_qubits)
            for _ in range(self._n_repeats):
                # Apply Hadamard gates
                for i in range(n_qubits):
                    circuit.h(i)
                # Encode features as RZ rotations
                for i in range(n_qubits):
                    circuit.rz(i, vec[i] * 2 * np.pi)
                # Apply entanglement
                pairs = self._get_entanglement_pairs(n_qubits)
                for i, j in pairs:
                    circuit.pauli_rzz(i, j, (np.pi - vec[i]) * (np.pi - vec[j]))
            enc_cirs.append(circuit)

        return enc_cirs
