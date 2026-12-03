# PatchworkPropagation

`PatchworkPropagation` is a Julia library for simulating quantum circuits and quantum dynamics with *Patchwork Propagation*. It builds on [PauliPropagation.jl](https://github.com/SparqleSim/PauliPropagation.jl) for the Pauli basis and [MajoranaPropagation.jl](https://github.com/SparqleSim/MajoranaPropagation.jl) for fermionic bases. The evolved states can be used for estimating expectation values and can also be sampled.

Patchwork Propagation evolves a quantum state through its reduced states on overlapping *patches* of qubits, each stored as the expectation values ⟨P⟩ (coefficients) of all Pauli strings P on the patch. Commonly the patches are all connected sets of at most ℓ qubits of the device's coupling graph, where the expansion order ℓ sets the cost, but any sets of qubits can be added manually. This is particularly relevant for geometries with important structures that are less local, or for estimating high-weight or long-range observables. Gates update the stored coefficients, but when they require coefficients that are not stored, they can be estimated via a *conditional closure*, which assumes that the outcome on the qubit the gate adds depends on the rest of the string only through a few nearby qubits. The closure is accurate for states that are close to spatially Markovian.


## Installation

> Requires Julia 1.11 or later.

`PatchworkPropagation` is not a registered package but source code to run and adapt. Download this repository and install its dependencies once, from its folder:

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

This installs PauliPropagation.jl from the Julia registry and MajoranaPropagation.jl from GitHub, at the commit pinned in `Project.toml`. In Julia started with `julia --project=.` from the same folder, load the module with

```julia
using PauliPropagation
include("src/PatchworkPropagation.jl")
using .PatchworkPropagation
```

## Quick Start

Consider the Ising chain in a tilted field on 10 qubits, evolved from |0…0⟩ by Trotter steps of X and Z rotations on every qubit and ZZ rotations between neighbours. A `PatchworkPauliSum` holds the state, here by the expectation values of all Pauli strings on connected sets of at most ℓ = 4 qubits of the chain:

```julia
using PauliPropagation
include("src/PatchworkPropagation.jl")
using .PatchworkPropagation

nq = 10
topology = bricklayertopology(nq)                       # the bonds of the chain
psum = zerostate!(PatchworkPauliSum(nq, topology, 4))   # |0…0⟩ on the patches of ℓ = 4

# one Trotter step, the angles fixed in the gates
circuit = [[PauliRotation(:X, q, 0.2) for q in 1:nq];
           [PauliRotation(:Z, q, 0.1) for q in 1:nq];
           [PauliRotation([:Z, :Z], [q, q + 1], 0.3) for q in 1:nq-1]]
```

`propagate!` propagates the sum in place, here through 20 Trotter steps:

```julia
propagate!(repeat(circuit, 20), psum; heisenberg=false)

getcoeff(psum, :Z, 5)   # ⟨Z₅⟩ = 0.772, against 0.789 exactly
```

`heisenberg=false` propagates in the Schrödinger picture, where the sum holds a state. The strings that the gates need beyond the patches are then estimated by the conditional closure on nearby qubits (by default 3) of the topology the sum was built from. The keyword `closure` sets another one, for example `closure=ConditionalClosure(topology; depth=2)` to condition on 2 qubits, and `closure=nothing` truncates these strings instead, which gives ⟨Z₅⟩ = 0.708 here. Both approach the exact value as ℓ grows, and `PatchworkPauliSum(nq, [1:nq])`, whose one patch holds all qubits, is exact.

Every call of `propagate!` on a sum sets up the closure and allocates the buffers that its gates write into. When you call it many times, for example to read an expectation value after every Trotter step, propagate in a `PropagationCache` instead, which holds the sum together with these and keeps them from call to call:

```julia
psum = zerostate!(PatchworkPauliSum(nq, topology, 4))
cache = PropagationCache(psum)
expectations = Float64[]
for step in 1:20
    propagate!(circuit, cache; heisenberg=false)   # propagates psum itself
    push!(expectations, getcoeff(psum, :Z, 5))     # ⟨Z₅⟩ after every step, 0.772 after the last
end
```

In the Heisenberg picture the sum holds an observable, which is propagated through the circuit backwards, with the strings that leave the patches truncated:

```julia
observable = add!(PatchworkPauliSum(nq, topology, 4), PauliString(nq, :Z, 5))
propagate!(repeat(circuit, 20), observable; heisenberg=true)
overlapwithzero(observable)   # ⟨0…0|U†Z₅U|0…0⟩ = 0.708, as from the truncated state
```

As in PauliPropagation.jl, circuits are written in the order in which they act on a state, and parametrized gates take their parameters as the third argument, `propagate!(circuit, psum, thetas; kwargs...)`.

## Features

### Sampling bitstrings

`sample` draws bitstrings from the state a `PatchworkPauliSum` holds, measured in the computational basis:

```julia
bitstrings = sample(psum, 10_000)   # a Vector of BitVectors, true for the outcome 1
```

The sampling is autoregressive: the qubits are drawn one at a time in a sampling order, each conditioned on the outcomes of its context C, a few qubits drawn before it. The conditional probabilities come from the quasi-marginals q given by the expectation values of the strings of Z alone. Since these can be negative for an approximate state, their absolute values are normalized, p(x_j = b | x_C) = |q(x_C, b)| / (|q(x_C, 0)| + |q(x_C, 1)|).

Every call of `sample` on a sum first chooses the contexts and computes all conditional probabilities. When you draw from a state several times, or want the probability of a bitstring, build a `PatchworkSampler` instead, which does this once and keeps the result:

```julia
sampler = PatchworkSampler(psum)         # the contexts and all conditional probabilities
bitstrings = sample(sampler, 10_000)     # drawing a bitstring costs a few operations per qubit
probability(sampler, bitstrings[1])      # the probability of drawing the first one
logprobability(sampler, bitstrings[1])   # its natural logarithm for precision
```

- `probability(sampler, bitstring)` gives the probability with which the sampler draws a bitstring, and `logprobability(sampler, bitstring)` its natural logarithm. The probability of a bitstring of many qubits underflows to zero, so use the logarithm there.
- `sample(psum, n)` and `PatchworkSampler(psum)` take the same keywords, and `sample(rng, psum, n)` and `sample(rng, sampler, n)` draw with the random number generator `rng`.
- The qubits are drawn in increasing order, or in the order given as `sampling_order`.
- The context of a qubit is made of the qubits drawn before it, nearest on the graph of the topology first and the one drawn first of two equally near, each taken if it forms a patch together with the qubit and the qubits already taken. `context_size` caps their number, which is otherwise as large as the patches allow (ℓ − 1 for connected sets of at most ℓ qubits). With `context_size=0` every qubit is drawn on its own.
- The topology is the one the sum was built from, or the one given as `topology`. A sum built from a list of patches without `topology=…` keeps none, and sampling it needs `topology`, `contexts` or `context_size=0`.
- `contexts` sets the contexts by hand: for every qubit, up to 20 qubits drawn before it. Strings of Z outside the patches then count as zero.
- To sample in another basis, rotate the state by single-qubit gates first.

### Imaginary-time evolution

The imaginary-time rotations of PauliPropagation.jl take the state ρ to e^(−τP/2) ρ e^(−τP/2), which is then normalized. From the maximally mixed state, they prepare thermal states, here e^(−βH) / Tr e^(−βH) at β = 1 for the Ising chain H = Σ Z_q Z_(q+1) + Σ X_q, in Trotter steps of dβ = 0.05:

```julia
dβ = 0.05
cooling = [[ImaginaryPauliRotation(:X, q, dβ) for q in 1:nq];
           [ImaginaryPauliRotation([:Z, :Z], [q, q + 1], dβ) for q in 1:nq-1]]
thermal = maxmixedstate!(PatchworkPauliSum(nq, topology, 4))
propagate!(repeat(cooling, 20), thermal; heisenberg=false)
getcoeff(thermal, [:Z, :Z], [5, 6])   # ⟨Z₅Z₆⟩ = -0.565, against -0.570 for the same steps exactly
```

### Fermions

Two more sums hold states of fermions on the sites of a lattice, numbered as in MajoranaPropagation.jl, with an up and a down fermion on every site when `spinful=true`. Their patches are the fermions of clusters of sites: the connected sets of at most ℓ sites, given the bonds and ℓ, or clusters of your own.

- A `PatchworkDiracSum` holds a state that conserves the number of particles of either spin by the expectation values of its *Dirac strings*, the products of the letters z = 1 − 2n, c† and c with as many c† as c of either spin. It propagates through hops, densities and on-site interactions, in the Schrödinger picture.
- A `PatchworkMajoranaSum` holds the Majorana strings of even weight. It needs no symmetry and propagates states or operators through every gate of MajoranaPropagation.jl, in either picture, but for a state that conserves the number of particles it stores several times more numbers than a `PatchworkDiracSum`.

Both need MajoranaPropagation.jl loaded besides the module. A Trotter step of the Fermi–Hubbard model on a 3 × 3 lattice, with hopping 1, interaction 4 and time step 0.1, from doubly occupied even sites:

```julia
using MajoranaPropagation

lattice = rectangletopology(3, 3)
dsum = PatchworkDiracSum(9, lattice, 3; spinful=true)   # clusters of at most 3 sites

# a product state of blocks of fermions, each with its state as pairs (occupation => amplitude), fermion f at bit f - 1
blocks = [(fermions=[2s - 1, 2s], terms=[(iseven(s) ? 3 << (2s - 2) : 0) => 1.0]) for s in 1:9]
productstate!(dsum, blocks)

hubbard = [[FermionicRotation(hop, [a, b]) for (a, b) in lattice for hop in (:hopup, :hopdn)];
           [FermionicRotation(:nupndn, [s]) for s in 1:9]]
thetas = [fill(-0.1, 2length(lattice)); fill(0.4, 9)]
propagate!(hubbard, dsum, thetas; pairgates=true)   # the up and down hop of a bond at once
zexpectation(dsum, [5], [5])                        # ⟨z₅↑ z₅↓⟩
```

The same in the Majorana basis:

```julia
msum = PatchworkMajoranaSum(9, lattice, 3; spinful=true)
productstate!(msum, blocks)                      # or fockstate!(msum, fock) for a FockState
propagate!(hubbard, msum, thetas; heisenberg=false)
getcoeff(msum, MajoranaString(18, [17, 18]))    # ⟨2n − 1⟩ of fermion 9, the up fermion of site 5
```

Both sums read the expectation of a Majorana string with `getcoeff(sum, ::MajoranaString)` and that of a `MajoranaSum` O with `MajoranaPropagation.scalarproduct(sum, O)`.

## Performance Considerations

- The patches set the cost: a patch of w qubits holds 3^w Pauli strings. Start with a small expansion order ℓ and increase it until the expectation values you need stop changing.
- The conditional closure costs more per gate than truncation, but it is usually far more accurate at the same ℓ. `closure=ConditionalClosure(topology; depth)` sets the number of qubits it conditions on; the default of 3 gave the best accuracy for the cost in our simulations.
- Start Julia with several threads, for example `julia --threads=8`, over which `propagate!` spreads the patches a gate changes. Pass `thread=false` when you run several propagations in parallel yourself.
- When propagating step by step, propagate in a `PropagationCache`, as in the Quick Start, which keeps its closure and buffers from call to call.
- `PatchworkPauliSum(Float32, …)`, and likewise the fermionic sums, store their coefficients in single precision, which halves the memory.
- In the Dirac basis, `pairgates=true` applies an up hop and the down hop of the same bond and angle that follows it as one gate. This is faster, and truncates once for both hops instead of after each.

## Important Notes and Caveats

- `propagate!` needs the picture: `heisenberg=false` for a state, `heisenberg=true` for an observable. There is no default, since that of PauliPropagation.jl, the Heisenberg picture, would propagate a state backwards. A `PatchworkDiracSum` holds states only and needs no keyword.
- A state is held by the expectation values ⟨P⟩ of its strings, so the identity has coefficient 1 and ⟨O⟩ = `scalarproduct(psum, O)` for a Pauli sum O.
- A `PatchworkPauliSum` built from a topology closes a state by `ConditionalClosure(topology)` unless `propagate!` is given another `closure`, or `closure=nothing` to truncate. A sum built from a list of patches keeps no topology and truncates by default, unless it is built with `topology=…`. The fermionic sums truncate by default.
- The conditional closure reads conditional expectations from the state it propagates, so it needs `heisenberg=false`. In the Heisenberg picture, the strings that leave the patches are truncated, unless you give a closure of your own.
- A `PatchworkPauliSum` is a Pauli sum of PauliPropagation.jl, and a `PatchworkMajoranaSum` a Majorana sum of MajoranaPropagation.jl: `getcoeff`, `set!`, `add!`, iteration over (string, coefficient) pairs, `norm`, the overlaps and the arithmetic work as usual. The sums hold every string on their patches and nothing else. A string outside the patches has coefficient zero, and giving it another is an error.
- The truncations of PauliPropagation.jl, `min_abs_coeff`, `max_weight`, `min_rel_coeff` and `customtruncfunc`, are available but off by default.
- A patch holds at most 20 qubits or fermions, and a cluster of a `PatchworkDiracSum` at most 12 sites.
- Imaginary-time rotations need the Schrödinger picture.
- Sampling is in the computational basis.

## Extending PatchworkPropagation

### Patches of your own

Any sets of qubits can be patches: a sum built from a list of sets holds them and all their subsets. Here, a ladder of two rows of 5 qubits holds its square plaquettes whole, besides the connected sets of at most 3 qubits:

```julia
ladder = rectangletopology(5, 2)
plaquettes = [[q, q + 1, q + 5, q + 6] for q in 1:4]
psum = zerostate!(PatchworkPauliSum(10, [connectedpatches(ladder, 3); plaquettes]; topology=ladder))
```

`connectedpatches(topology, ℓ)` lists the connected sets of at most ℓ qubits of a topology. The patches alone do not fix a topology, so the sum is given one as `topology`, on which `propagate!` then closes its states by default. The conditional closure works with any patches.

### Closures of your own

A closure is anything that can be called as `closure(term, outside, psum)`. It estimates a string `term` outside the patches by strings inside them, as pairs `(string, coefficient)` with ⟨term⟩ ≈ Σ coefficient ⟨string⟩, all strings integers as in PauliPropagation.jl. `outside` lists the qubits of the gate beyond the patch the string comes from. This closure takes the letters of the string on those qubits to be independent of the rest:

```julia
function productclosure(term, outside, psum)
    added = zero(term)   # the letters of the string on the qubits beyond the patch
    for qubit in outside
        added = setpauli(added, getpauli(term, qubit), qubit)
    end
    return [(term ⊻ added, getcoeff(psum, added))]   # ⟨term⟩ ≈ ⟨the rest⟩ ⟨added⟩
end

psum = zerostate!(PatchworkPauliSum(nq, topology, 4))
propagate!(circuit, psum; heisenberg=false, closure=productclosure)
```

For gates on one or two qubits, it estimates as `ConditionalClosure(topology; depth=0)` does, which conditions on no qubits, but string by string, and so more slowly. Closures of your own work with all three sums, and with Pauli and Majorana sums in both pictures. In the Heisenberg picture, a string that a gate takes outside the patches passes its coefficient on to the strings of its estimate, so an estimate that reads the state, as this one does, belongs to the Schrödinger picture.

### Gates of your own

A `PatchworkPauliSum` reads the action of every gate off PauliPropagation.jl, so a gate defined for PauliPropagation.jl works as it is, provided it keeps its qubits in a field `qinds` (or `qind`). For example, a SWAP gate:

```julia
struct MySWAP <: StaticGate
    qinds::Tuple{Int,Int}
end

# the action on a Pauli string in the Heisenberg picture
function PauliPropagation.apply(gate::MySWAP, pstr, coeff; kwargs...)
    q1, q2 = gate.qinds
    pauli1, pauli2 = getpauli(pstr, q1), getpauli(pstr, q2)
    return ((setpauli(setpauli(pstr, pauli2, q1), pauli1, q2), coeff),)
end

# the gate for the Schrödinger picture, its transpose, which for SWAP is the gate itself
PauliPropagation._toschrodinger(gate::MySWAP) = gate

propagate!([circuit; MySWAP((4, 5))], psum; heisenberg=false)
```

The [custom-gate notebook](https://github.com/SparqleSim/PauliPropagation.jl/blob/main/examples/5-custom-gates.ipynb) of PauliPropagation.jl shows more, such as parametrized gates.

## Checks

The scripts in `test/` check the library against exact state vectors, against PauliPropagation.jl and MajoranaPropagation.jl, and against reference implementations of the closure and the sampler. Each prints what it compares with the largest deviation it finds, and runs in under a minute:

```sh
julia --project=. test/paulis/check.jl          # Pauli sums against exact states and a reference closure
julia --project=. test/paulis/gatecheck.jl      # every gate of PauliPropagation.jl, in both pictures
julia --project=. test/paulis/imaginarycheck.jl # imaginary-time rotations
julia --project=. test/paulis/interfacecheck.jl # the sum as a Pauli sum of PauliPropagation.jl
julia --project=. test/paulis/samplingcheck.jl  # the sampler against exact distributions
julia --project=. test/dirac/check.jl           # the Dirac basis against state vectors
julia --project=. test/majoranas/check.jl       # the Majorana basis against state vectors and MajoranaPropagation.jl
```

## Citation

This code accompanies the papers

- M. S. Rudolph and Z. Holmes, *Exploiting system geometry and spatial Markovianity to simulate quantum circuits*, which introduces Patchwork Propagation and its conditional closure, and
- M. Minervini, J. Goldman, M. M. Wilde, Z. Holmes and M. S. Rudolph, *Sampling from Pauli Representations of Quantum States*, which introduces the sampler.

If you use it in your research, please cite them.
