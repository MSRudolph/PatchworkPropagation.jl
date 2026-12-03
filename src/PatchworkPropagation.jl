"""
Patchwork Propagation: a state held by its moments on patches, sets of qubits or of fermions closed under taking
subsets, each patch with its coefficients in a vector of its own. A `PatchworkPauliSum` is a Pauli sum of
PauliPropagation holding the coefficients of all Pauli strings on its patches, propagated through the gates of
PauliPropagation in either picture. A `PatchworkMajoranaSum` is a Majorana sum of MajoranaPropagation holding a state
or an operator of fermions by the Majorana strings of even weight on its patches, propagated through any gate of
MajoranaPropagation in either picture. A `PatchworkDiracSum` holds a state of fermions that conserves the number of
particles of either spin by its Dirac strings, the products of the letters z, c† and c with as many c† as c of either
spin, propagated through the hops and density gates of MajoranaPropagation. `propagate!` applies every gate to the
patches it changes and truncates the terms that leave the patches or closes them, estimating them by terms in the
patches. `sample` draws bitstrings from the state a Pauli sum holds, one qubit at a time, each
conditioned on the outcomes of the qubits of its context.

The module needs PauliPropagation and MajoranaPropagation:

    using PauliPropagation
    include("path/to/PatchworkPropagation/src/PatchworkPropagation.jl")
    using .PatchworkPropagation
"""
module PatchworkPropagation

using LinearAlgebra
using Random
using PauliPropagation
using PauliPropagation: PropagationBase, FrozenGate, ImaginaryPauliRotation, AbstractPauliSum, getinttype, setpauli,
    getpauli, terms, numcoefftype, maxabscoeff, inttostring, toheisenberg
import PauliPropagation: propagate!, propagate, applytoall!, getcoeff, set!, add!, nqubits, coefftype, overlapwithzero
using MajoranaPropagation: MajoranaPropagation, MajoranaSum, MajoranaString, MajoranaRotation, FermionicRotation,
    ImaginaryMajoranaRotation, ImaginaryFermionicRotation, FockState, AbstractMajoranaSum
import MajoranaPropagation: nfermions, overlapwithfock

# masks.jl, covers.jl and threads.jl contain what every sum shares: sets as masks, the connected sets of a topology and
# their closure under subsets, and the threads of a gate.
include("masks.jl")
include("covers.jl")
include("threads.jl")

# basis/ contains the letters of the three bases: Pauli strings and the layout of a patch vector, Majorana strings with
# their phases and their even layout, and the Dirac strings of the Dirac basis.
include("basis/paulis.jl")
include("basis/majoranas.jl")
include("basis/dirac.jl")

# sums/ contains the sums with their covers and states, and the storage they share as term sums of PauliPropagation,
# with the coefficients of single terms.
include("sums/paulis.jl")
include("sums/majoranas.jl")
include("sums/dirac.jl")
include("sums/storage.jl")

# gates/ contains the maps of the gates on their targets, shared by Pauli and Majorana strings, and the local maps and
# orbits of the gates of the Dirac basis.
include("gates/gates.jl")
include("gates/paulis.jl")
include("gates/majoranas.jl")
include("gates/dirac.jl")

# closures/ contains the conditional closure, the choice of its closed and conditioning qubits, and how it estimates
# Pauli strings.
include("closures/closures.jl")
include("closures/paulis.jl")

# propagation/ contains the propagation caches, the step of a gate in the sums of patches with its kernels for Pauli
# and Majorana strings, and the passes and orbits of the Dirac basis.
include("propagation/cache.jl")
include("propagation/engine.jl")
include("propagation/paulis.jl")
include("propagation/majoranas.jl")
include("propagation/dirac.jl")
include("propagation/diracorbits.jl")

# sampling.jl contains the sampler of bitstrings from the state a Pauli sum holds.
include("sampling.jl")

export
    PatchworkPauliSum,
    PatchworkMajoranaSum,
    PatchworkDiracSum,
    zerostate!,
    maxmixedstate!,
    fockstate!,
    productstate!,
    zexpectation,
    connectedpatches,
    ConditionalClosure,
    PatchworkSampler,
    sample,
    logprobability,
    probability

end
