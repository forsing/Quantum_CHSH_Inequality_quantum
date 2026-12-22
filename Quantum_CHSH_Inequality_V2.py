# Quantum_CHSH_Inequality V2 
# CHSH - CLAUSER-HORNE-SHIMONY-HOLT



# =====================================================================
# Quantum_CHSH_Inequality_V2.py
# =====================================================================
#
# CLAUSER - HORNE - SHIMONY - HOLT
#
# QUANTUM PREDICTIVE CORE
#
# 741 Quantum Pair Memories
# Unitary Historical Evolution
# Quantum Bell State
# Five-Qubit CHSH Game
# Four Quantum Measurement Settings
# Born Joint Interaction Distribution
# Exact Partition Function
# Exact Global MAP
#
# NO CLASSICAL ML
# NO CLASSICAL REGRESSION
# NO EM
# NO ADAM
# NO RIDGE
# NO L-BFGS-B
# NO RANDOM SAMPLING
#
# LOTO 7/39
#
# Python 3.11.13
# Qiskit 1.4.4
# Apple M1 Pro
# 16 GB RAM
#
# Lokalna simulacija kvantnih kola.
# Bez izvrsavanja na fizickom kvantnom racunaru.
#
# =====================================================================


import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import math
import random
import hashlib
import itertools
import re

from pathlib import Path
from dataclasses import dataclass

import numpy as np

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit.quantum_info import Operator


# =====================================================================
# REPRODUKTIVNOST
# =====================================================================

random.seed(39)
np.random.seed(39)


# =====================================================================
# CSV FAJLOVI
# =====================================================================



FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101_loto_2992.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4740_k101_loto_plus_1748.csv"),
)



# =====================================================================
# KONFIGURACIJA
# =====================================================================

N_NUMBERS = 39
DRAW_SIZE = 7

N_PAIRS = math.comb(
    N_NUMBERS,
    2
)

N_DRAW_PAIRS = math.comb(
    DRAW_SIZE,
    2
)

N_INTERACTIONS = (
    3 * math.comb(DRAW_SIZE, 4)
)

MEMORY_QUBITS = 2
GAME_QUBITS = 5

MEMORY_DIMENSION = 4

MAX_CONSECUTIVE = 4

TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15

MIN_ROWS = 150

MAP_BATCH_SIZE = 32768

DETAILS = False
RUN_INTERNAL_CHECKS = True

EPS = 1.0e-14

LINE = "=" * 66


# =====================================================================
# INDEKSI PAROVA
# =====================================================================

PAIR_I, PAIR_J = np.triu_indices(
    N_NUMBERS,
    k=1
)

PAIR_I = PAIR_I.astype(np.int64)
PAIR_J = PAIR_J.astype(np.int64)

PAIR_IDS = np.arange(
    N_PAIRS,
    dtype=np.int64
)

PAIR_LOOKUP = np.full(

    (N_NUMBERS, N_NUMBERS),

    -1,

    dtype=np.int64

)

PAIR_LOOKUP[PAIR_I, PAIR_J] = PAIR_IDS
PAIR_LOOKUP[PAIR_J, PAIR_I] = PAIR_IDS

LOCAL_I, LOCAL_J = np.triu_indices(

    DRAW_SIZE,

    k=1

)

LOCAL_I = LOCAL_I.astype(np.int64)
LOCAL_J = LOCAL_J.astype(np.int64)

LOCAL_QUADRUPLES = tuple(

    itertools.combinations(

        range(DRAW_SIZE),

        4

    )

)


# =====================================================================
# PARAMETRI KVANTNE DINAMIKE
# =====================================================================

@dataclass(frozen=True)
class QuantumConfiguration:

    rotation: float

    phase: float

    coupling: float

    initial_angle: float


CONFIGURATIONS = (

    QuantumConfiguration(
        0.0015,
        0.0030,
        0.0010,
        0.38
    ),

    QuantumConfiguration(
        0.0030,
        0.0055,
        0.0018,
        0.38
    ),

    QuantumConfiguration(
        0.0050,
        0.0080,
        0.0030,
        0.48
    ),

    QuantumConfiguration(
        0.0080,
        0.0120,
        0.0045,
        0.48
    ),

    QuantumConfiguration(
        0.0120,
        0.0180,
        0.0070,
        0.58
    ),

)


# =====================================================================
# POMOCNE FUNKCIJE
# =====================================================================

def require(condition, message):

    if not condition:

        raise RuntimeError(message)


def resolve_files():

    if all(

        path.is_file()

        for path in FILES

    ):

        return FILES

    if all(

        path.is_file()

        for path in ALTERNATIVE_FILES

    ):

        return ALTERNATIVE_FILES

    missing = [

        str(path)

        for path in FILES

        if not path.is_file()

    ]

    raise FileNotFoundError(

        "Nije pronadjena kompletna grupa CSV fajlova: "

        + " | ".join(missing)

    )


def format_combination(combination):

    return " ".join(

        f"{int(number):02d}"

        for number in combination

    )


def make_signature(*arrays):

    digest = hashlib.sha256()

    for array in arrays:

        value = np.ascontiguousarray(
            array
        )

        digest.update(

            str(value.shape).encode("ascii")

        )

        digest.update(

            value.tobytes()

        )

    return digest.hexdigest()


def maximum_run(combination):

    values = sorted(

        int(number)

        for number in combination

    )

    if not values:

        return 0

    longest = 1
    current = 1

    for previous, value in zip(

        values[:-1],

        values[1:]

    ):

        if value == previous + 1:

            current += 1

        else:

            current = 1

        longest = max(

            longest,

            current

        )

    return longest


def validate_combination(combination):

    require(

        len(combination) == DRAW_SIZE,

        "NEXT nema sedam brojeva."

    )

    require(

        len(set(combination)) == DRAW_SIZE,

        "NEXT sadrzi duplikate."

    )

    require(

        all(

            1 <= number <= N_NUMBERS

            for number in combination

        ),

        "NEXT ima broj izvan intervala 1-39."

    )

    require(

        maximum_run(combination) <= MAX_CONSECUTIVE,

        "NEXT ima vise od cetiri uzastopna broja."

    )


# =====================================================================
# UCITAVANJE CSV PODATAKA
# =====================================================================

def load_csv(path):

    rows = []

    with path.open(

        "r",

        encoding="utf-8-sig",

        newline=""

    ) as handle:

        for line_number, raw in enumerate(

            handle,

            1

        ):

            line = raw.strip()

            if not line:

                continue

            line = line.replace('"', "")

            parts = [

                item

                for item in re.split(

                    r"[,;\s|]+",

                    line

                )

                if item

            ]

            if len(parts) != DRAW_SIZE:

                raise ValueError(

                    f"{path.name}, red {line_number}: "

                    f"ocekujem 7 brojeva, dobijeno {len(parts)}."

                )

            try:

                values = tuple(

                    int(item)

                    for item in parts

                )

            except ValueError as error:

                raise ValueError(

                    f"{path.name}, red {line_number}: "

                    "neispravan ceo broj."

                ) from error

            if len(set(values)) != DRAW_SIZE:

                raise ValueError(

                    f"{path.name}, red {line_number}: "

                    "duplirani brojevi."

                )

            if min(values) < 1 or max(values) > N_NUMBERS:

                raise ValueError(

                    f"{path.name}, red {line_number}: "

                    "broj izvan intervala 1-39."

                )

            rows.append(

                tuple(sorted(values))

            )

    require(

        len(rows) >= MIN_ROWS,

        f"{path.name}: nedovoljno istorijskih kola."

    )

    return np.asarray(

        rows,

        dtype=np.int16

    )


def encode_draws(draws):

    encoded = np.zeros(

        (len(draws), N_NUMBERS),

        dtype=np.uint8

    )

    encoded[

        np.arange(len(draws))[:, None],

        draws - 1

    ] = 1

    require(

        np.all(

            encoded.sum(axis=1) == DRAW_SIZE

        ),

        "Neispravno binarno kodiranje."

    )

    return encoded


# =====================================================================
# KVANTNI ULAZ PAROVA
# =====================================================================
#
# Za svaki od 741 para postoje tri ulazna stanja:
#
# 0 = nijedan clan para nije izvucen
# 1 = izvucen je jedan clan para
# 2 = izvucena su oba clana para
#
# Koristimo neposrednu informaciju svakog kola.
#
# Nema istorijskih tabela ucestalosti.
# Nema klasicnih regresionih procena.
#
# =====================================================================

def encode_pair_states(encoded):

    states = (

        encoded[:, PAIR_I] +

        encoded[:, PAIR_J]

    ).astype(np.uint8)

    require(

        np.all(states <= 2),

        "Neispravan ulaz para."

    )

    require(

        np.all(

            np.sum(

                states == 2,

                axis=1

            ) == N_DRAW_PAIRS

        ),

        "Kolo nema tacno 21 puni par."

    )

    return states


def draw_pair_indices(draws):

    zero_based = draws.astype(

        np.int64

    ) - 1

    result = PAIR_LOOKUP[

        zero_based[:, LOCAL_I],

        zero_based[:, LOCAL_J]

    ]

    require(

        np.all(result >= 0),

        "Neispravan indeks para."

    )

    return result


# =====================================================================
# KVANTNA MEMORIJA PAROVA
# =====================================================================
#
# Svaki par ima zasebno dvokubitno stanje:
#
# |psi_ij> =
#
#     a00 |00>
#   + a01 |01>
#   + a10 |10>
#   + a11 |11>
#
# Pocetak:
#
#     Bellovo stanje |Phi+>
#
# Nakon pripreme primenjuje se pocetna rotacija.
#
# Svaki istorijski prelaz menja amplitude
# nekomutirajucim unitarnim operatorima.
#
# Za svaki par koristimo celu istoriju.
#
# =====================================================================

class QuantumPairEvolution:

    def __init__(

        self,

        configuration

    ):

        self.configuration = configuration

        self.initial = self.prepare_initial_state()

        self.operators = np.empty(

            (3, 3, 4, 4),

            dtype=np.complex128

        )

        for previous in range(3):

            for observed in range(3):

                circuit = self.build_transition(

                    previous,

                    observed

                )

                self.operators[

                    previous,

                    observed

                ] = np.asarray(

                    Operator(circuit).data,

                    dtype=np.complex128

                )

        product = (

            self.operators.conj().swapaxes(

                -1,

                -2

            )

            @ self.operators

        )

        require(

            np.allclose(

                product,

                np.eye(4),

                atol=1.0e-10,

                rtol=0.0

            ),

            "Istorijska evolucija nije unitarna."

        )

    def prepare_initial_state(self):

        circuit = QuantumCircuit(

            MEMORY_QUBITS

        )

        circuit.h(0)

        circuit.cx(0, 1)

        circuit.ry(

            self.configuration.initial_angle,

            0

        )

        state = Statevector.from_instruction(

            circuit

        )

        amplitudes = np.asarray(

            state.data,

            dtype=np.complex128

        )

        require(

            abs(

                np.vdot(

                    amplitudes,

                    amplitudes

                ).real - 1.0

            ) < 1.0e-12,

            "Pocetno Bellovo stanje nije normalizovano."

        )

        return amplitudes

    def build_transition(

        self,

        previous,

        observed

    ):

        configuration = self.configuration

        rotation = configuration.rotation

        phase = configuration.phase

        coupling = configuration.coupling

        # Strukturno centriranje prema broju
        # clanova para u izvucenoj sedmorki.

        expected_members = (

            2.0 * DRAW_SIZE /

            N_NUMBERS

        )

        expected_joint = (

            DRAW_SIZE * (DRAW_SIZE - 1) /

            (N_NUMBERS * (N_NUMBERS - 1))

        )

        member_signal = (

            float(observed) -

            expected_members

        )

        pair_signal = (

            float(observed == 2) -

            expected_joint

        )

        previous_signal = (

            float(previous) -

            expected_members

        )

        temporal_change = (

            float(observed) -

            float(previous)

        )

        circuit = QuantumCircuit(

            MEMORY_QUBITS

        )

        # ---------------------------------------------------------
        # 1. Istorijska faza prethodnog stanja
        # ---------------------------------------------------------

        circuit.rz(

            phase * previous_signal,

            0

        )

        circuit.rz(

            -0.73 * phase * previous_signal,

            1

        )

        # ---------------------------------------------------------
        # 2. Kvantni upis posmatranog rezultata
        # ---------------------------------------------------------

        circuit.ry(

            -rotation * member_signal,

            0

        )

        circuit.rx(

            0.71 * rotation * member_signal,

            1

        )

        # ---------------------------------------------------------
        # 3. Korelisana evolucija dva kubita
        # ---------------------------------------------------------

        circuit.rxx(

            2.0 * coupling * pair_signal,

            0,

            1

        )

        circuit.ryy(

            -1.31 * coupling * pair_signal,

            0,

            1

        )

        # ---------------------------------------------------------
        # 4. Interakcija prethodnog i sadasnjeg stanja
        # ---------------------------------------------------------

        circuit.rzz(

            coupling *

            previous_signal *

            member_signal,

            0,

            1

        )

        # ---------------------------------------------------------
        # 5. Vremenska faza
        # ---------------------------------------------------------

        circuit.rz(

            phase * temporal_change,

            0

        )

        circuit.ry(

            0.43 * rotation * pair_signal,

            1

        )

        return circuit

    def evolve(

        self,

        memory,

        previous,

        observed

    ):

        operators = self.operators[

            previous,

            observed

        ]

        updated = np.einsum(

            "bij,bj->bi",

            operators,

            memory

        )

        norms = np.sum(

            np.abs(updated) ** 2,

            axis=1

        )

        require(

            np.all(np.isfinite(norms)),

            "Kvantna memorija sadrzi nekonacne vrednosti."

        )

        require(

            np.max(

                np.abs(norms - 1.0)

            ) < 1.0e-9,

            "Kvantna evolucija ne cuva normu."

        )

        updated /= np.sqrt(

            norms

        )[:, None]

        return updated


# =====================================================================
# QUANTUM CHSH GAME
# =====================================================================
#
# Pet kubita:
#
# q0 = Alice
# q1 = Bob
# q2 = pitanje x
# q3 = pitanje y
# q4 = rezultat CHSH igre
#
# Uslov pobede:
#
#     a XOR b = x AND y
#
# Alice merne baze:
#
#     A0 = 0
#     A1 = pi/2
#
# Bob merne baze:
#
#     B0 = pi/4
#     B1 = -pi/4
#
# CHSH izraz:
#
#     S = E00 + E01 + E10 - E11
#
# Verovatnoca pobede:
#
#     P_win = 1/2 + S/8
#
# Ovde se P_win direktno dobija Bornovim pravilom
# sa izlaznog kubita q4.
#
# =====================================================================

class QuantumCHSHGame:

    def __init__(self):

        self.circuit = self.build_game_circuit()

        self.unitary = np.asarray(

            Operator(self.circuit).data,

            dtype=np.complex128

        )

        # Pomocni kubiti pocinju u |000>.
        # Prve cetiri kolone opisuju sva moguca
        # stanja dva memorijska kubita.

        self.active = self.unitary[

            :,

            :MEMORY_DIMENSION

        ]

        identity = (

            self.active.conj().T @

            self.active

        )

        require(

            np.allclose(

                identity,

                np.eye(4),

                atol=1.0e-11,

                rtol=0.0

            ),

            "CHSH kolo ne cuva normu."

        )

        # q4 je najvisi bit.
        # Indeksi 16-31 odgovaraju pobedi.

        winning = self.active[

            16:32,

            :

        ]

        self.win_effect = (

            winning.conj().T @

            winning

        )

        self.correlation_effects = (

            self.build_correlation_effects()

        )

        self.validate_effects()

    def build_game_circuit(self):

        circuit = QuantumCircuit(

            GAME_QUBITS

        )

        # Superpozicija cetiri kombinacije pitanja.

        circuit.h(2)

        circuit.h(3)

        # Alice bira mernu bazu prema pitanju x.

        circuit.cry(

            -math.pi / 2.0,

            2,

            0

        )

        # Bob bira mernu bazu prema pitanju y.

        circuit.ry(

            -math.pi / 4.0,

            1

        )

        circuit.cry(

            math.pi / 2.0,

            3,

            1

        )

        # Kvantni registar uslova pobede.
        #
        # q4 = 1 XOR a XOR b XOR (x AND y)

        circuit.x(4)

        circuit.cx(0, 4)

        circuit.cx(1, 4)

        circuit.ccx(2, 3, 4)

        return circuit

    def build_correlation_effects(self):

        effects = np.zeros(

            (4, 4, 4),

            dtype=np.complex128

        )

        for basis in range(32):

            alice = (

                basis >> 0

            ) & 1

            bob = (

                basis >> 1

            ) & 1

            x = (

                basis >> 2

            ) & 1

            y = (

                basis >> 3

            ) & 1

            setting = 2 * x + y

            parity = (

                1.0 if alice == bob

                else -1.0

            )

            row = self.active[

                basis

            ]

            effects[setting] += (

                4.0 *

                parity *

                np.outer(

                    row.conj(),

                    row

                )

            )

        return effects

    def validate_effects(self):

        require(

            np.allclose(

                self.win_effect,

                self.win_effect.conj().T,

                atol=1.0e-11,

                rtol=0.0

            ),

            "CHSH merni operator nije hermitski."

        )

        eigenvalues = np.linalg.eigvalsh(

            self.win_effect

        )

        require(

            eigenvalues.min() >= -1.0e-10

            and

            eigenvalues.max() <= 1.0 + 1.0e-10,

            "CHSH POVM efekat nije ispravan."

        )

        witness = (

            self.correlation_effects[0] +

            self.correlation_effects[1] +

            self.correlation_effects[2] -

            self.correlation_effects[3]

        )

        expected_effect = (

            0.5 * np.eye(4) +

            witness / 8.0

        )

        require(

            np.allclose(

                expected_effect,

                self.win_effect,

                atol=1.0e-10,

                rtol=0.0

            ),

            "CHSH igra i cetiri korelacije nisu saglasne."

        )

    def predict(

        self,

        memory

    ):

        # Bornova verovatnoca pobede.
        #
        # E_win je direktno izveden iz Qiskit kola.

        probabilities = np.einsum(

            "bi,ij,bj->b",

            memory.conj(),

            self.win_effect,

            memory

        )

        require(

            np.max(

                np.abs(probabilities.imag)

            ) < 1.0e-9,

            "CHSH verovatnoca ima imaginarnu komponentu."

        )

        probabilities = probabilities.real

        lower = (

            0.5 -

            math.sqrt(2.0) / 4.0

        )

        upper = (

            0.5 +

            math.sqrt(2.0) / 4.0

        )

        require(

            np.all(np.isfinite(probabilities)),

            "Neispravna CHSH verovatnoca."

        )

        require(

            np.all(probabilities >= lower - 1.0e-9)

            and

            np.all(probabilities <= upper + 1.0e-9),

            "CHSH igra prelazi kvantnu granicu."

        )

        return probabilities

    def predict_dephased(

        self,

        memory

    ):

        # Potpuna dekoherencija u racunskoj bazi.
        #
        # Zadrzavamo dijagonalne populacije.
        # Uklanjamo vandijagonalne koherencije.

        populations = np.abs(

            memory

        ) ** 2

        diagonal = np.diag(

            self.win_effect

        ).real

        probabilities = (

            populations @ diagonal

        )

        require(

            np.all(probabilities >= 0.25 - 1.0e-9)

            and

            np.all(probabilities <= 0.75 + 1.0e-9),

            "Dekoherentna CHSH igra prelazi klasicnu granicu."

        )

        return probabilities

    def correlations(

        self,

        memory

    ):

        result = np.einsum(

            "bi,sij,bj->bs",

            memory.conj(),

            self.correlation_effects,

            memory

        )

        require(

            np.max(

                np.abs(result.imag)

            ) < 1.0e-9,

            "CHSH korelacije imaju imaginarnu komponentu."

        )

        result = result.real

        require(

            np.max(

                np.abs(result)

            ) <= 1.0 + 1.0e-9,

            "CHSH korelacija izvan granica."

        )

        return result

    def direct_prediction(

        self,

        amplitudes

    ):

        amplitudes = np.asarray(

            amplitudes,

            dtype=np.complex128

        )

        circuit = QuantumCircuit(

            GAME_QUBITS

        )

        circuit.initialize(

            amplitudes,

            [0, 1]

        )

        circuit.compose(

            self.circuit,

            inplace=True

        )

        state = Statevector.from_instruction(

            circuit

        )

        probabilities = np.abs(

            state.data

        ) ** 2

        return float(

            probabilities[16:].sum()

        )


# =====================================================================
# KVANTNI PREDIKTIVNI MODEL
# =====================================================================

class QuantumCHSHMemory:

    def __init__(

        self,

        configuration,

        game

    ):

        self.configuration = configuration

        self.game = game

        self.evolution = QuantumPairEvolution(

            configuration

        )

        self.memory = np.broadcast_to(

            self.evolution.initial,

            (

                N_PAIRS,

                MEMORY_DIMENSION

            )

        ).copy()

        self.transitions = 0

    def predict(self):

        return self.game.predict(

            self.memory

        )

    def predict_dephased(self):

        return self.game.predict_dephased(

            self.memory

        )

    def update(

        self,

        previous,

        observed

    ):

        self.memory = self.evolution.evolve(

            self.memory,

            previous,

            observed

        )

        self.transitions += 1

    def validate_memory(self):

        norms = np.sum(

            np.abs(self.memory) ** 2,

            axis=1

        )

        require(

            np.allclose(

                norms,

                1.0,

                atol=1.0e-9,

                rtol=0.0

            ),

            "Memorijska stanja nisu normalizovana."

        )

        require(

            np.all(np.isfinite(self.memory)),

            "Memorija ima neispravne amplitude."

        )

    def concurrence(self):

        # Konkurencija cistog dvokubitnog stanja.
        #
        # C = 2 |a00*a11 - a01*a10|

        a = self.memory[:, 0]

        b = self.memory[:, 1]

        c = self.memory[:, 2]

        d = self.memory[:, 3]

        result = 2.0 * np.abs(

            a * d -

            b * c

        )

        require(

            np.all(result <= 1.0 + 1.0e-9),

            "Neispravna vrednost kvantne spregnutosti."

        )

        return np.clip(

            result,

            0.0,

            1.0

        )


# =====================================================================
# HRONOLOSKA KVANTNA EVOLUCIJA
# =====================================================================

@dataclass
class QuantumSequence:

    predictions: np.ndarray

    dephased: np.ndarray

    model: QuantumCHSHMemory


def run_sequence(

    states,

    configuration,

    game,

    start_scoring,

    stop_transition,

    include_reference=False

):

    require(

        0 <= start_scoring < stop_transition <= len(states) - 1,

        "Neispravan interval istorijskih prelaza."

    )

    model = QuantumCHSHMemory(

        configuration,

        game

    )

    size = (

        stop_transition -

        start_scoring

    )

    predictions = np.empty(

        (size, N_PAIRS),

        dtype=np.float64

    )

    if include_reference:

        dephased = np.empty_like(

            predictions

        )

    else:

        dephased = None

    for position in range(

        stop_transition

    ):

        previous = states[

            position

        ]

        if position >= start_scoring:

            destination = (

                position -

                start_scoring

            )

            # 1. Predikcija sledeceg kola.

            predictions[

                destination

            ] = model.predict()

            if include_reference:

                dephased[

                    destination

                ] = model.predict_dephased()

        # 2. Tek nakon predikcije uvodimo stvarni rezultat.

        observed = states[

            position + 1

        ]

        # 3. Unitarna promena svih 741 memorija.

        model.update(

            previous,

            observed

        )

    require(

        model.transitions == stop_transition,

        "Nisu obradjeni svi istorijski prelazi."

    )

    model.validate_memory()

    return QuantumSequence(

        predictions=predictions,

        dephased=dephased,

        model=model

    )


# =====================================================================
# ZAJEDNICKA KVANTNA INTERAKCIJA
# =====================================================================
#
# Za svaku cetvorku razlicitih brojeva:
#
#     a, b, c, d
#
# postoje tri disjunktna povezivanja:
#
#     (a,b)(c,d)
#     (a,c)(b,d)
#     (a,d)(b,c)
#
# Svaki proizvod predstavlja verovatnocu zajednicke
# pobede dva nezavisno pripremljena CHSH sistema.
#
# Sedmorka ima 35 cetvorki.
#
# Svaka cetvorka ima tri povezivanja.
#
# Ukupno:
#
#     35 * 3 = 105 interakcija.
#
# =====================================================================


# =====================================================================
# EGZAKTNA NORMALIZACIJA
# =====================================================================
#
# Za tezine grana w_e:
#
# E = suma w_e
#
# Q = suma w_e^2
#
# d_i = suma tezina grana koje sadrze i
#
# Zbir proizvoda svih disjunktnih parova:
#
# D = (E^2 + Q - suma d_i^2) / 2
#
# Svaka interakcija koristi cetiri razlicita broja.
#
# Broj sedmorki koje je sadrze:
#
#     C(35,3)
#
# Z = C(35,3) * D
#
# =====================================================================

def disjoint_mass(

    edge_values,

    vertex_count,

    left,

    right

):

    edge_values = np.asarray(

        edge_values,

        dtype=np.float64

    )

    if edge_values.ndim == 1:

        edge_values = edge_values[

            None,

            :

        ]

    batch, edges = edge_values.shape

    require(

        edges == len(left) == len(right),

        "Neslaganje broja grana."

    )

    total = edge_values.sum(

        axis=1

    )

    squares = np.einsum(

        "ij,ij->i",

        edge_values,

        edge_values

    )

    degrees = np.zeros(

        (batch, vertex_count),

        dtype=np.float64

    )

    for index in range(edges):

        values = edge_values[

            :,

            index

        ]

        degrees[

            :,

            int(left[index])

        ] += values

        degrees[

            :,

            int(right[index])

        ] += values

    degree_squares = np.einsum(

        "ij,ij->i",

        degrees,

        degrees

    )

    mass = 0.5 * (

        total ** 2 +

        squares -

        degree_squares

    )

    require(

        np.all(np.isfinite(mass)),

        "Neispravna masa disjunktnih sistema."

    )

    require(

        np.all(mass >= -1.0e-8),

        "Negativna masa disjunktnih sistema."

    )

    return np.maximum(

        mass,

        0.0

    )


def exact_partition_function(

    probabilities

):

    full_mass = disjoint_mass(

        probabilities,

        N_NUMBERS,

        PAIR_I,

        PAIR_J

    )

    multiplicity = math.comb(

        N_NUMBERS - 4,

        DRAW_SIZE - 4

    )

    partition = (

        multiplicity *

        full_mass

    )

    require(

        np.all(np.isfinite(partition))

        and

        np.all(partition > 0.0),

        "Neispravan normalizacioni faktor."

    )

    return partition


def observed_mass(

    probabilities,

    target_pairs

):

    selected = np.take_along_axis(

        probabilities,

        target_pairs,

        axis=1

    )

    mass = disjoint_mass(

        selected,

        DRAW_SIZE,

        LOCAL_I,

        LOCAL_J

    )

    require(

        np.all(mass > 0.0),

        "Istorijska sedmorka ima nultu masu."

    )

    return mass


def conditional_nll(

    probabilities,

    target_pairs

):

    require(

        len(probabilities) == len(target_pairs),

        "Istorijske predikcije i ciljevi nisu poravnati."

    )

    numerator = observed_mass(

        probabilities,

        target_pairs

    )

    denominator = exact_partition_function(

        probabilities

    )

    require(

        np.all(

            numerator <= denominator *

            (1.0 + 1.0e-10)

        ),

        "Masa kombinacije veca je od ukupne mase."

    )

    log_probability = (

        np.log(numerator) -

        np.log(denominator)

    )

    result = -float(

        np.mean(log_probability)

    )

    require(

        math.isfinite(result),

        "NLL nije konacan."

    )

    return result


# =====================================================================
# HRONOLOSKA VALIDACIJA
# =====================================================================
#
# Biramo konfiguraciju unitarnog kvantnog kola.
#
# Ne treniramo klasicni izlazni model.
#
# Svaka konfiguracija prolazi kroz istoriju
# od prvog raspolozivog prelaza.
#
# =====================================================================

def select_configuration(

    states,

    target_indices,

    game,

    train_end,

    validation_end

):

    validation_targets = target_indices[

        train_end + 1:

        validation_end + 1

    ]

    best_configuration = None

    best_nll = math.inf

    scores = []

    for configuration in CONFIGURATIONS:

        sequence = run_sequence(

            states,

            configuration,

            game,

            start_scoring=train_end,

            stop_transition=validation_end,

            include_reference=False

        )

        nll = conditional_nll(

            sequence.predictions,

            validation_targets

        )

        scores.append(

            (

                configuration,

                nll

            )

        )

        if nll < best_nll:

            best_nll = nll

            best_configuration = configuration

    require(

        best_configuration is not None,

        "Validacija nije izabrala konfiguraciju."

    )

    return (

        best_configuration,

        best_nll,

        scores

    )


# =====================================================================
# MATRICA CHSH VEROVATNOCA
# =====================================================================

def pair_matrix(

    probabilities

):

    matrix = np.zeros(

        (N_NUMBERS, N_NUMBERS),

        dtype=np.float64

    )

    matrix[

        PAIR_I,

        PAIR_J

    ] = probabilities

    matrix[

        PAIR_J,

        PAIR_I

    ] = probabilities

    require(

        np.allclose(

            matrix,

            matrix.T,

            atol=1.0e-13,

            rtol=0.0

        ),

        "Matrica parova nije simetricna."

    )

    return matrix


# =====================================================================
# KVANTNI TENZOR CETVORKI
# =====================================================================
#
# Svaka cetvorka unapred dobija tacnu masu
# tri disjunktna povezivanja.
#
# T[a,b,c,d] =
#
#     P_ab P_cd
#     +
#     P_ac P_bd
#     +
#     P_ad P_bc
#
# Cuvamo samo sortirane cetvorke.
#
# Velicina punog tenzora:
#
#     39^4 * 8 bajtova
#
# Priblizno 18.5 MB.
#
# =====================================================================

def build_quadruple_tensor(

    matrix

):

    width = len(matrix)

    tensor = np.zeros(

        (width, width, width, width),

        dtype=np.float64

    )

    count = math.comb(

        width,

        4

    )

    iterator = itertools.combinations(

        range(width),

        4

    )

    quadruples = np.fromiter(

        itertools.chain.from_iterable(

            iterator

        ),

        dtype=np.int16,

        count=4 * count

    ).reshape(

        -1,

        4

    )

    a = quadruples[:, 0]

    b = quadruples[:, 1]

    c = quadruples[:, 2]

    d = quadruples[:, 3]

    values = (

        matrix[a, b] * matrix[c, d]

        +

        matrix[a, c] * matrix[b, d]

        +

        matrix[a, d] * matrix[b, c]

    )

    require(

        np.all(values > 0.0),

        "Cetvorka ima nepozitivnu masu."

    )

    tensor[

        a,

        b,

        c,

        d

    ] = values

    return tensor


# =====================================================================
# MASA SEDMORKE PREKO 35 CETVORKI
# =====================================================================

def candidate_masses(

    tensor,

    candidates

):

    result = np.zeros(

        len(candidates),

        dtype=np.float64

    )

    for a, b, c, d in LOCAL_QUADRUPLES:

        result += tensor[

            candidates[:, a],

            candidates[:, b],

            candidates[:, c],

            candidates[:, d]

        ]

    return result


# =====================================================================
# DIREKTNA PROVERA 105 PROIZVODA
# =====================================================================

def direct_combination_mass(

    matrix,

    combination

):

    products = []

    for a, b, c, d in itertools.combinations(

        combination,

        4

    ):

        products.append(

            matrix[a, b] *

            matrix[c, d]

        )

        products.append(

            matrix[a, c] *

            matrix[b, d]

        )

        products.append(

            matrix[a, d] *

            matrix[b, c]

        )

    require(

        len(products) == N_INTERACTIONS,

        "Sedmorka nema 105 interakcija."

    )

    return math.fsum(

        float(value)

        for value in products

    )


# =====================================================================
# OGRANICENJE UZASTOPNIH BROJEVA
# =====================================================================

def allowed_rows(

    combinations

):

    allowed = np.ones(

        len(combinations),

        dtype=bool

    )

    width = combinations.shape[1]

    for start in range(

        width - MAX_CONSECUTIVE

    ):

        difference = (

            combinations[

                :,

                start + MAX_CONSECUTIVE

            ]

            -

            combinations[

                :,

                start

            ]

        )

        allowed &= (

            difference != MAX_CONSECUTIVE

        )

    return allowed


# =====================================================================
# GENERISANJE TROJKI ZA EGZAKTNU PRETRAGU
# =====================================================================

def make_triples(

    start,

    stop

):

    width = stop - start

    if width < 3:

        return np.empty(

            (0, 3),

            dtype=np.int16

        )

    count = math.comb(

        width,

        3

    )

    iterator = itertools.combinations(

        range(start, stop),

        3

    )

    result = np.fromiter(

        itertools.chain.from_iterable(

            iterator

        ),

        dtype=np.int16,

        count=3 * count

    )

    return result.reshape(

        -1,

        3

    )


# =====================================================================
# EXACT GLOBAL MAP
# =====================================================================
#
# Svaka sortirana sedmorka poseduje jedinstveni
# cetvrti broj.
#
# Leva trojka < centralni broj < desna trojka.
#
# Ova dekompozicija obuhvata sve moguce sedmorke.
#
# Koristimo blokovsku vektorizovanu enumeraciju.
#
# =====================================================================

@dataclass
class MAPResult:

    combination: tuple

    mass: float

    total_candidates: int

    allowed_candidates: int


def exact_global_map(

    matrix,

    batch_size=MAP_BATCH_SIZE

):

    width = len(matrix)

    require(

        matrix.shape == (width, width),

        "Neispravna matrica za MAP."

    )

    require(

        width >= DRAW_SIZE,

        "Nedovoljno brojeva za MAP."

    )

    tensor = build_quadruple_tensor(

        matrix

    )

    best_mass = -math.inf

    best_combination = None

    total_candidates = 0

    allowed_candidates = 0

    for pivot in range(

        3,

        width - 3

    ):

        left = make_triples(

            0,

            pivot

        )

        right = make_triples(

            pivot + 1,

            width

        )

        left_count = len(left)

        right_count = len(right)

        total = (

            left_count *

            right_count

        )

        if total == 0:

            continue

        for start in range(

            0,

            total,

            batch_size

        ):

            stop = min(

                start + batch_size,

                total

            )

            indices = np.arange(

                start,

                stop,

                dtype=np.int64

            )

            left_indices = (

                indices //

                right_count

            )

            right_indices = (

                indices %

                right_count

            )

            candidates = np.empty(

                (

                    len(indices),

                    DRAW_SIZE

                ),

                dtype=np.int16

            )

            candidates[:, :3] = left[

                left_indices

            ]

            candidates[:, 3] = pivot

            candidates[:, 4:] = right[

                right_indices

            ]

            total_candidates += len(

                candidates

            )

            allowed = allowed_rows(

                candidates

            )

            candidates = candidates[

                allowed

            ]

            allowed_candidates += len(

                candidates

            )

            if len(candidates) == 0:

                continue

            masses = candidate_masses(

                tensor,

                candidates

            )

            require(

                np.all(np.isfinite(masses))

                and

                np.all(masses > 0.0),

                "Neispravna masa MAP kandidata."

            )

            local_index = int(

                np.argmax(masses)

            )

            local_mass = float(

                masses[local_index]

            )

            local_combination = tuple(

                int(value) + 1

                for value in candidates[

                    local_index

                ]

            )

            if (

                local_mass > best_mass

                or

                (

                    local_mass == best_mass

                    and

                    (

                        best_combination is None

                        or

                        local_combination < best_combination

                    )

                )

            ):

                best_mass = local_mass

                best_combination = (

                    local_combination

                )

    require(

        total_candidates == math.comb(

            width,

            DRAW_SIZE

        ),

        "MAP nije obuhvatio sve sedmorke."

    )

    require(

        best_combination is not None,

        "Nije pronadjen dozvoljeni maksimum."

    )

    return MAPResult(

        combination=best_combination,

        mass=best_mass,

        total_candidates=total_candidates,

        allowed_candidates=allowed_candidates

    )


# =====================================================================
# NEXT
# =====================================================================

@dataclass
class NextPrediction:

    combination: tuple

    mass: float

    probability: float

    partition: float

    probabilities: np.ndarray

    correlations: np.ndarray

    witness: np.ndarray

    concurrence: np.ndarray

    total_candidates: int

    allowed_candidates: int


def predict_next(

    model

):

    probabilities = model.predict()

    correlations = model.game.correlations(

        model.memory

    )

    witness = (

        correlations[:, 0] +

        correlations[:, 1] +

        correlations[:, 2] -

        correlations[:, 3]

    )

    reconstructed = (

        0.5 +

        witness / 8.0

    )

    require(

        np.allclose(

            reconstructed,

            probabilities,

            atol=1.0e-10,

            rtol=0.0

        ),

        "CHSH korelacije i Bornova predikcija nisu saglasne."

    )

    require(

        np.max(

            np.abs(witness)

        ) <= 2.0 * math.sqrt(2.0) + 1.0e-9,

        "Prekoracena je Tsirelsonova granica."

    )

    concurrence = model.concurrence()

    matrix = pair_matrix(

        probabilities

    )

    partition = float(

        exact_partition_function(

            probabilities

        )[0]

    )

    result = exact_global_map(

        matrix

    )

    validate_combination(

        result.combination

    )

    zero_based = tuple(

        value - 1

        for value in result.combination

    )

    direct_mass = direct_combination_mass(

        matrix,

        zero_based

    )

    require(

        math.isclose(

            direct_mass,

            result.mass,

            rel_tol=1.0e-10,

            abs_tol=1.0e-10

        ),

        "MAP masa se ne slaze sa 105 direktnih proizvoda."

    )

    probability = (

        direct_mass /

        partition

    )

    require(

        0.0 < probability <= 1.0,

        "NEXT verovatnoca izvan granica."

    )

    return NextPrediction(

        combination=result.combination,

        mass=direct_mass,

        probability=probability,

        partition=partition,

        probabilities=probabilities.copy(),

        correlations=correlations.copy(),

        witness=witness.copy(),

        concurrence=concurrence.copy(),

        total_candidates=result.total_candidates,

        allowed_candidates=result.allowed_candidates

    )


# =====================================================================
# INTERNA PROVERA IDEALNOG BELL STANJA
# =====================================================================

def check_ideal_bell_game(

    game

):

    circuit = QuantumCircuit(2)

    circuit.h(0)

    circuit.cx(0, 1)

    bell = np.asarray(

        Statevector.from_instruction(

            circuit

        ).data,

        dtype=np.complex128

    )

    predicted = float(

        game.predict(

            bell[None, :]

        )[0]

    )

    direct = game.direct_prediction(

        bell

    )

    expected = (

        0.5 +

        math.sqrt(2.0) / 4.0

    )

    require(

        abs(

            predicted -

            expected

        ) < 1.0e-10,

        "Idealna CHSH igra ne daje ocekivanu verovatnocu."

    )

    require(

        abs(

            direct -

            expected

        ) < 1.0e-10,

        "Direktno Qiskit kolo nema ispravan Bellov rezultat."

    )

    correlations = game.correlations(

        bell[None, :]

    )[0]

    witness = (

        correlations[0] +

        correlations[1] +

        correlations[2] -

        correlations[3]

    )

    require(

        abs(

            witness -

            2.0 * math.sqrt(2.0)

        ) < 1.0e-10,

        "Standardna CHSH provera nije ispravna."

    )

    dephased = float(

        game.predict_dephased(

            bell[None, :]

        )[0]

    )

    require(

        dephased <= 0.75 + 1.0e-10,

        "Dekoherentno stanje prelazi klasicnu granicu."

    )

    require(

        predicted > dephased,

        "Idealno Bellovo stanje nema ocekivani doprinos koherencije."

    )


# =====================================================================
# DIREKTNA PROVERA PETOKUBITNOG KOLA
# =====================================================================

def check_direct_qiskit(

    game

):

    for configuration in CONFIGURATIONS:

        evolution = QuantumPairEvolution(

            configuration

        )

        state = evolution.initial.copy()

        for previous, observed in (

            (0, 1),

            (1, 2),

            (2, 0),

            (0, 0),

            (0, 2),

            (2, 1)

        ):

            state = (

                evolution.operators[

                    previous,

                    observed

                ]

                @ state

            )

        predicted = float(

            game.predict(

                state[None, :]

            )[0]

        )

        direct = game.direct_prediction(

            state

        )

        require(

            abs(

                predicted -

                direct

            ) < 1.0e-10,

            "Kompajlirani CHSH operator se ne slaze sa Qiskit kolom."

        )

        correlations = game.correlations(

            state[None, :]

        )[0]

        witness = (

            correlations[0] +

            correlations[1] +

            correlations[2] -

            correlations[3]

        )

        require(

            abs(

                predicted -

                (0.5 + witness / 8.0)

            ) < 1.0e-10,

            "Cetiri korelacije daju pogresan CHSH rezultat."

        )


# =====================================================================
# PROVERA UNITARNE ISTORIJSKE EVOLUCIJE
# =====================================================================

def check_historical_evolution():

    configuration = CONFIGURATIONS[2]

    evolution = QuantumPairEvolution(

        configuration

    )

    first = evolution.operators[

        0,

        1

    ]

    second = evolution.operators[

        1,

        2

    ]

    commutator = (

        first @ second -

        second @ first

    )

    require(

        np.linalg.norm(

            commutator

        ) > 1.0e-12,

        "Istorijske kvantne operacije neocekivano komutiraju."

    )

    initial = evolution.initial

    circuit = QuantumCircuit(2)

    circuit.initialize(

        initial,

        [0, 1]

    )

    direct_state = initial.copy()

    for previous, observed in (

        (0, 1),

        (1, 2),

        (2, 0),

        (0, 1)

    ):

        transition = evolution.build_transition(

            previous,

            observed

        )

        circuit.compose(

            transition,

            inplace=True

        )

        direct_state = (

            evolution.operators[

                previous,

                observed

            ]

            @ direct_state

        )

    simulated = np.asarray(

        Statevector.from_instruction(

            circuit

        ).data,

        dtype=np.complex128

    )

    overlap = abs(

        np.vdot(

            simulated,

            direct_state

        )

    )

    require(

        abs(overlap - 1.0) < 1.0e-10,

        "Istorijska evolucija se ne slaze sa direktnim Qiskit kolom."

    )


# =====================================================================
# PROVERA HRONOLOGIJE
# =====================================================================

def check_temporal_causality(

    game

):

    encoded = np.zeros(

        (32, N_NUMBERS),

        dtype=np.uint8

    )

    for row in range(len(encoded)):

        positions = (

            np.arange(DRAW_SIZE) +

            row * 3

        ) % N_NUMBERS

        encoded[row, positions] = 1

    modified = encoded.copy()

    modified[17:] = np.roll(

        modified[17:],

        shift=5,

        axis=1

    )

    first_states = encode_pair_states(

        encoded

    )

    second_states = encode_pair_states(

        modified

    )

    configuration = CONFIGURATIONS[2]

    first = run_sequence(

        first_states,

        configuration,

        game,

        start_scoring=0,

        stop_transition=31

    )

    second = run_sequence(

        second_states,

        configuration,

        game,

        start_scoring=0,

        stop_transition=31

    )

    require(

        np.allclose(

            first.predictions[:17],

            second.predictions[:17],

            atol=1.0e-12,

            rtol=0.0

        ),

        "Buduci rezultat utice na prethodnu predikciju."

    )

    require(

        np.max(

            np.abs(

                first.predictions[18:] -

                second.predictions[18:]

            )

        ) > 1.0e-10,

        "Kvantna memorija ne reaguje na promenu istorije."

    )


# =====================================================================
# PROVERA EGZAKTNE NORMALIZACIJE I MAP MAKSIMUMA
# =====================================================================

def check_partition_and_map():

    width = 11

    left, right = np.triu_indices(

        width,

        k=1

    )

    matrix = np.zeros(

        (width, width),

        dtype=np.float64

    )

    for first, second in zip(

        left,

        right

    ):

        value = (

            0.25 +

            0.011 * (first + 1) +

            0.009 * (second + 1) +

            0.007 *

            (

                (first + 2) *

                (second + 3) % 11

            )

        )

        if first < 5 and second < 5:

            value += 0.30

        matrix[first, second] = value

        matrix[second, first] = value

    full_mass = float(

        disjoint_mass(

            matrix[left, right],

            width,

            left,

            right

        )[0]

    )

    partition = (

        math.comb(

            width - 4,

            DRAW_SIZE - 4

        )

        *

        full_mass

    )

    tensor = build_quadruple_tensor(

        matrix

    )

    brute_partition = 0.0

    brute_best = -math.inf

    for combination in itertools.combinations(

        range(width),

        DRAW_SIZE

    ):

        direct = direct_combination_mass(

            matrix,

            combination

        )

        candidate = np.asarray(

            combination,

            dtype=np.int64

        )[None, :]

        fast = float(

            candidate_masses(

                tensor,

                candidate

            )[0]

        )

        require(

            math.isclose(

                direct,

                fast,

                rel_tol=1.0e-11,

                abs_tol=1.0e-11

            ),

            "Tenzor cetvorki ima pogresnu masu."

        )

        brute_partition += direct

        if maximum_run(

            combination

        ) <= MAX_CONSECUTIVE:

            brute_best = max(

                brute_best,

                direct

            )

    require(

        math.isclose(

            partition,

            brute_partition,

            rel_tol=1.0e-10,

            abs_tol=1.0e-9

        ),

        "Normalizacija se ne slaze sa enumeracijom."

    )

    result = exact_global_map(

        matrix,

        batch_size=23

    )

    require(

        math.isclose(

            result.mass,

            brute_best,

            rel_tol=1.0e-10,

            abs_tol=1.0e-10

        ),

        "Globalni MAP se ne slaze sa enumeracijom."

    )

    require(

        maximum_run(

            result.combination

        ) <= MAX_CONSECUTIVE,

        "MAP nije postovao ogranicenje uzastopnih brojeva."

    )


# =====================================================================
# PROVERA GRANICNIH SLUCAJEVA
# =====================================================================

def check_equal_probabilities():

    probability = 0.625

    equal = np.full(

        N_PAIRS,

        probability,

        dtype=np.float64

    )

    partition = float(

        exact_partition_function(

            equal

        )[0]

    )

    expected = (

        math.comb(

            N_NUMBERS,

            DRAW_SIZE

        )

        *

        N_INTERACTIONS

        *

        probability ** 2

    )

    require(

        math.isclose(

            partition,

            expected,

            rel_tol=1.0e-11,

            abs_tol=1.0e-8

        ),

        "Pogresna normalizacija jednakih CHSH verovatnoca."

    )


def run_internal_checks(

    game

):

    check_ideal_bell_game(

        game

    )

    check_direct_qiskit(

        game

    )

    check_historical_evolution()

    check_temporal_causality(

        game

    )

    check_partition_and_map()

    check_equal_probabilities()


# =====================================================================
# REZULTATI
# =====================================================================

@dataclass
class DatasetResult:

    path: Path

    validation_nll: float

    test_nll: float

    dephased_test_nll: float

    configuration: QuantumConfiguration

    prediction: NextPrediction

    data_signature: str

    memory_signature: str


# =====================================================================
# OBRADA JEDNOG CSV FAJLA
# =====================================================================

def process_dataset(

    path,

    game

):

    print()

    print(

        path.name,

        flush=True

    )

    draws = load_csv(

        path

    )

    encoded = encode_draws(

        draws

    )

    states = encode_pair_states(

        encoded

    )

    target_indices = draw_pair_indices(

        draws

    )

    transitions = len(draws) - 1

    train_end = int(

        transitions *

        TRAIN_FRACTION

    )

    validation_end = int(

        transitions *

        (

            TRAIN_FRACTION +

            VALIDATION_FRACTION

        )

    )

    require(

        0 < train_end < validation_end < transitions,

        "Pogresna hronoloska podela."

    )

    # =============================================================
    # 1. VALIDACIJA
    # =============================================================

    (

        configuration,

        validation_nll,

        validation_scores

    ) = select_configuration(

        states,

        target_indices,

        game,

        train_end,

        validation_end

    )

    print(

        f"VALIDACIJA | NLL {validation_nll:.8f}",

        flush=True

    )

    # =============================================================
    # 2. NEZAVISNI HRONOLOSKI TEST
    # =============================================================

    sequence = run_sequence(

        states,

        configuration,

        game,

        start_scoring=validation_end,

        stop_transition=transitions,

        include_reference=True

    )

    test_targets = target_indices[

        validation_end + 1:

    ]

    test_nll = conditional_nll(

        sequence.predictions,

        test_targets

    )

    dephased_test_nll = conditional_nll(

        sequence.dephased,

        test_targets

    )

    print(

        f"TEST       | NLL {test_nll:.8f}",

        flush=True

    )

    # =============================================================
    # 3. ZAVRSNA KVANTNA MEMORIJA
    # =============================================================
    #
    # Svi istorijski prelazi su vec obradjeni.
    #
    # Konfiguracija je izabrana pre testa.
    #
    # Rezultati testa ulaze u memoriju tek nakon
    # njihove pojedinacne predikcije.
    #
    # =============================================================

    final_model = sequence.model

    require(

        final_model.transitions == transitions,

        "Zavrsna memorija nije obradila celu istoriju."

    )

    final_model.validate_memory()

    # =============================================================
    # 4. NEXT
    # =============================================================

    prediction = predict_next(

        final_model

    )

    print(

        "NEXT       | " +

        format_combination(

            prediction.combination

        ),

        flush=True

    )

    # =============================================================
    # DETALJNA DIJAGNOSTIKA
    # =============================================================

    if DETAILS:

        print()

        print(

            f"Istorijska kola: {len(draws)}"

        )

        print(

            f"Istorijski prelazi: {transitions}"

        )

        print(

            f"Trening: {train_end}"

        )

        print(

            f"Validacija: {validation_end - train_end}"

        )

        print(

            f"Test: {transitions - validation_end}"

        )

        print()

        print("KVANTNA KONFIGURACIJA")

        print(

            f"Rotation: "

            f"{configuration.rotation:.8f}"

        )

        print(

            f"Phase: "

            f"{configuration.phase:.8f}"

        )

        print(

            f"Coupling: "

            f"{configuration.coupling:.8f}"

        )

        print(

            f"Initial angle: "

            f"{configuration.initial_angle:.8f}"

        )

        print()

        print("KVANTNA MEMORIJA")

        print(

            f"Broj memorija: {N_PAIRS}"

        )

        print(

            f"Memorijski kubiti: {MEMORY_QUBITS}"

        )

        print(

            f"CHSH kubiti: {GAME_QUBITS}"

        )

        print(

            f"Srednja konkurencija: "

            f"{prediction.concurrence.mean():.10f}"

        )

        print(

            f"Minimalna konkurencija: "

            f"{prediction.concurrence.min():.10f}"

        )

        print(

            f"Maksimalna konkurencija: "

            f"{prediction.concurrence.max():.10f}"

        )

        print()

        print("CHSH TEST")

        print(

            f"Quantum    | NLL "

            f"{test_nll:.10f}"

        )

        print(

            f"Dephased   | NLL "

            f"{dephased_test_nll:.10f}"

        )

        print(

            f"Razlika    | "

            f"{dephased_test_nll - test_nll:+.10f}"

        )

        print()

        print("NEXT CHSH STANJA")

        print(

            f"Minimum S: "

            f"{prediction.witness.min():.10f}"

        )

        print(

            f"Maksimum S: "

            f"{prediction.witness.max():.10f}"

        )

        print(

            f"Parova sa |S| > 2: "

            f"{np.count_nonzero(np.abs(prediction.witness) > 2.0)}"

        )

        print(

            f"Minimum P_win: "

            f"{prediction.probabilities.min():.10f}"

        )

        print(

            f"Maksimum P_win: "

            f"{prediction.probabilities.max():.10f}"

        )

        print()

        print("NEXT NORMALIZACIJA")

        print(

            f"Masa: "

            f"{prediction.mass:.12f}"

        )

        print(

            f"Z: "

            f"{prediction.partition:.12f}"

        )

        print(

            f"NEXT P: "

            f"{prediction.probability:.14e}"

        )

        print(

            f"Pregledane kombinacije: "

            f"{prediction.total_candidates}"

        )

        print(

            f"Dozvoljene kombinacije: "

            f"{prediction.allowed_candidates}"

        )

        print()

        print("VALIDACIONI PARAMETRI")

        for candidate, score in validation_scores:

            print(

                f"R={candidate.rotation:.5f} | "

                f"F={candidate.phase:.5f} | "

                f"C={candidate.coupling:.5f} | "

                f"NLL={score:.10f}"

            )

        print()

        print("NEXT KVANTNI PAROVI")

        for first, second in itertools.combinations(

            prediction.combination,

            2

        ):

            index = PAIR_LOOKUP[

                first - 1,

                second - 1

            ]

            witness = float(

                prediction.witness[index]

            )

            probability = float(

                prediction.probabilities[index]

            )

            concurrence = float(

                prediction.concurrence[index]

            )

            print(

                f"{first:02d}-{second:02d} | "

                f"S={witness:+.8f} | "

                f"Pwin={probability:.8f} | "

                f"C={concurrence:.8f}"

            )

    data_signature = make_signature(

        encoded

    )

    memory_signature = make_signature(

        final_model.memory,

        prediction.probabilities,

        prediction.correlations

    )

    return DatasetResult(

        path=path,

        validation_nll=validation_nll,

        test_nll=test_nll,

        dephased_test_nll=dephased_test_nll,

        configuration=configuration,

        prediction=prediction,

        data_signature=data_signature,

        memory_signature=memory_signature

    )


# =====================================================================
# PROVERA ISTIH NEXT KOMBINACIJA
# =====================================================================

def verify_duplicate_predictions(results):

    for first, second in itertools.combinations(

        results,

        2

    ):

        a = first.prediction

        b = second.prediction

        if a.combination != b.combination:

            continue

        print()

        print("PROVERA ISTOG NEXT REZULTATA")

        print(first.path.name)

        print(second.path.name)

        if first.data_signature == second.data_signature:

            print(

                "Upozorenje: identicni ulazni podaci."

            )

            continue

        if first.memory_signature == second.memory_signature:

            print(

                "Upozorenje: razliciti ulazi daju identicnu memoriju."

            )

            continue

        first_span = float(

            np.ptp(a.probabilities)

        )

        second_span = float(

            np.ptp(b.probabilities)

        )

        if (

            first_span < 1.0e-12

            or

            second_span < 1.0e-12

        ):

            print(

                "Upozorenje: degenerisana CHSH raspodela."

            )

            continue

        normalized_first = (

            a.probabilities /

            a.probabilities.sum()

        )

        normalized_second = (

            b.probabilities /

            b.probabilities.sum()

        )

        if np.allclose(

            normalized_first,

            normalized_second,

            atol=1.0e-13,

            rtol=1.0e-10

        ):

            print(

                "Upozorenje: prakticno iste relativne CHSH aktivnosti."

            )

            continue

        first_matrix = pair_matrix(

            a.probabilities

        )

        second_matrix = pair_matrix(

            b.probabilities

        )

        selected = tuple(

            number - 1

            for number in a.combination

        )

        first_mass = direct_combination_mass(

            first_matrix,

            selected

        )

        second_mass = direct_combination_mass(

            second_matrix,

            selected

        )

        require(

            math.isclose(

                first_mass,

                a.mass,

                rel_tol=1.0e-10,

                abs_tol=1.0e-10

            ),

            "Pogresna masa prvog NEXT rezultata."

        )

        require(

            math.isclose(

                second_mass,

                b.mass,

                rel_tol=1.0e-10,

                abs_tol=1.0e-10

            ),

            "Pogresna masa drugog NEXT rezultata."

        )

        print(

            "Razlicite kvantne memorije daju isti MAP maksimum."

        )


# =====================================================================
# MAIN
# =====================================================================

def main():

    print(LINE)

    print("Quantum CHSH Inequality V2")

    print("741 Quantum Memories | Unitary Historical Evolution")

    print("Qiskit 5 Qubits | Quantum CHSH Game")

    print("105 Joint Interactions | Exact Global MAP")

    print(

        LINE,

        flush=True

    )

    files = resolve_files()

    game = QuantumCHSHGame()

    if RUN_INTERNAL_CHECKS:

        run_internal_checks(

            game

        )

    results = []

    for path in files:

        result = process_dataset(

            path,

            game

        )

        results.append(

            result

        )

    verify_duplicate_predictions(

        results

    )

    print()

    print(LINE)


# =====================================================================
# ENTRY POINT
# =====================================================================

if __name__ == "__main__":

    main()



"""
==================================================================
Quantum CHSH Inequality V2
741 Quantum Memories | Unitary Historical Evolution
Qiskit 5 Qubits | Quantum CHSH Game
105 Joint Interactions | Exact Global MAP
==================================================================

loto7_4740_k101.csv
VALIDACIJA | NLL 16.54707319
TEST       | NLL 16.54657018
NEXT       | 11 22 23 26 33 34 37

loto7_4740_k101_loto_2992.csv
VALIDACIJA | NLL 16.54869354
TEST       | NLL 16.54805489
NEXT       | 08 16 21 22 23 35 38

loto7_4740_k101_loto_plus_1748.csv
VALIDACIJA | NLL 16.54872366
TEST       | NLL 16.54838430
NEXT       | 02 07 08 11 23 26 34

==================================================================
"""



"""
Klasični deo ostaje za učitavanje CSV-a, upravljanje simulatorom, validaciju i dekodiranje rezultata.

Potpuno kvantni prediktivni mehanizam bez klasičnog ML. 

Zadržavam četiri CHSH korelacije i svih 741 parova iz V1. 
Klasičnu procenu uglova menjam kvantnom evolucijom, pa iz amplituda nastaje raspodela cele sedmorke.


Komponenta	            V1	                    V2
Istorijsko učenje	    Statističke procene	    Unitarna kvantna evolucija
Memorija	            Klasične tabele	        741 dvokubitno stanje
Merni uglovi	        Statistički određeni	Fiksne CHSH merne baze
CHSH igra	            Proračun korelacija	    Qiskit kolo sa 5 kubita
Interakcije sedmorke	105	                    105
Klasični ML	            Da	                    Ne

Svaki istorijski prelaz menja kompleksne amplitude odgovarajućih parova. 
Qiskit izračunava verovatnoće pobede u CHSH igri koje neposredno određuju raspodelu sedmorke.


V2 nema klasični ML prediktor. 
Istorija menja kvantna stanja, a Qiskit CHSH kolo određuje aktivnosti svih 741 parova.

Matematički sam pregledao unitarnu evoluciju, CHSH konstrukciju, normalizaciju i globalni MAP. 
Ugrađene su provere direktnim Qiskit kolom i kontrolnom enumeracijom.
"""
