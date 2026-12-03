### engine.jl
##
# Propagation through a circuit, alike for every sum: the circuit prepared for the picture as its basis needs it
# (`preparecircuit`), and PropagationBase's loop over the gates in the propagation cache, with `applymergetruncate!` as
# the step: `applytoall!` applies the gate, nothing needs merging, and `truncate!` truncates as asked.
#
# The step of a gate in the sums whose patches hold strings, Pauli strings or Majorana strings: the gate's map
# (gates/gates.jl) applied to every patch it changes. A gate writes the new coefficients of the patches it changes into
# auxiliary blocks, reading the sum as it was before it, and then puts them in place of the old ones, which the cache
# keeps as spares for the next gate. The strings of a patch with the letters a on the gate's targets take in, for each
# input b of a, the weight times the strings that agree with them off those targets and carry b on them: all at once,
# as a slice of the patch those strings lie on, or, outside the patches, as the slices of their closed set, or not at
# all. The threads take the changed patches one by one.
#
# What depends on the basis, the layout of the strings in a patch vector and the signs of their products, lies in the
# kernels of propagation/paulis.jl and propagation/majoranas.jl, which the step calls through `inplacegate!` and
# `pullpatch!`.
##
###

## Propagation

"""
    propagate!(circuit, patchwork_sum, thetas=nothing; heisenberg, closure, thread=true, min_abs_coeff=0,
        max_weight=Inf, min_rel_coeff=nothing, customtruncfunc=nothing)
    propagate!(circuit, cache::PropagationCache, thetas=nothing; kwargs...)
    propagate(circuit, patchwork_sum, thetas=nothing; kwargs...)

Propagates the sum through `circuit`, gate by gate, with the parameters of its parametrized gates in `thetas`: with
`heisenberg=true` in the Heisenberg picture, where the sum holds an operator O and goes to U†OU, or with
`heisenberg=false` in the Schrödinger picture, where it holds a state ρ and goes to UρU†. A Pauli or Majorana sum
propagates in either picture and has to be given it, since the default of PauliPropagation, the Heisenberg picture,
would propagate a state backwards. The sum is propagated in a `PropagationCache` of it, or in the cache given;
`propagate` propagates a copy. `thread=false` propagates on one thread, as it has to inside a threaded loop.

The strings a gate needs outside the patches are truncated with `closure=nothing` or closed by `closure`: any
callable `closure(term, outside, patchwork_sum)` giving the estimate of a string as (string, coefficient) pairs of
strings in the sum (closures/closures.jl), in every sum and picture, string by string. In the Schrödinger picture a
string the gate reads outside takes its estimate; in the Heisenberg picture a string the gate makes outside passes its
coefficient on to the strings of its estimate. `ConditionalClosure(topology)` closes the Pauli strings of a state, in
the Schrödinger picture, a slice at a time. It is the default for a Pauli sum that holds a state and keeps a topology;
every other propagation truncates by default.

A `PatchworkPauliSum` takes any gates of PauliPropagation, frozen or not, in the pictures PauliPropagation prepares
them for. In the Schrödinger picture it also takes imaginary rotations, after which the sum is normalized. In the
Heisenberg picture ⟨O⟩ in a state is read with `overlapwithzero`, `overlapwithcomputational` or `overlapwithplus`, or
with `scalarproduct` with a sum holding the state.

A `PatchworkMajoranaSum` takes the gates of MajoranaPropagation, frozen or not: `MajoranaRotation`s and
`FermionicRotation`s in either picture and their imaginary versions in the Schrödinger picture, after which the sum is
normalized. In the Heisenberg picture ⟨O⟩ in a state is read with `overlapwithfock` or with `scalarproduct` with a sum
holding the state.

A `PatchworkDiracSum` holds a state and propagates in the Schrödinger picture alone, without being given it, through
`FermionicRotation`s of MajoranaPropagation that conserve the number of particles of either spin: for spinless
fermions the hop `:hop`, the density-density gate `:nn` and the density `:n`; for spinful fermions the hops `:hopup`
and `:hopdn`, the on-site interaction `:nupndn` and the densities `:nup` and `:ndn`. With `pairgates`, an up and a
down gate of the same sites and angle that follow each other, which commute, are applied at once, orbit by orbit, and
the circuit has no other hops or densities.

The truncations of PauliPropagation, `min_abs_coeff`, `max_weight` (of Pauli strings), `min_rel_coeff` and
`customtruncfunc`, act after every gate as `truncate!` does, by setting coefficients to zero; by default there are
none, the patches or supports being the truncation of the sum.
"""
function propagate!(circuit, cache::PatchworkCache, thetas=nothing; heisenberg::Union{Bool,Nothing}=nothing,
    closure=defaultclosure(cache, heisenberg), thread::Bool=true, min_abs_coeff::Real=0, max_weight::Real=Inf,
    min_rel_coeff=nothing, customtruncfunc=nothing, normalize_coeffs::Bool=true, kwargs...)

    if !normalize_coeffs
        throw(ArgumentError("a patchwork sum normalizes after every imaginary rotation"))
    end
    heisenberg = givenpicture(cache, heisenberg)

    circuit, thetas = preparecircuit(cache, circuit, thetas; heisenberg, closure, kwargs...)
    PropagationBase._propagate!(circuit, cache, thetas; heisenberg, closure, thread, min_abs_coeff, max_weight,
        min_rel_coeff, customtruncfunc)
    return cache
end

propagate(circuit, patchwork_sum::PatchworkSum, thetas=nothing; kwargs...) =
    propagate!(circuit, copy(patchwork_sum), thetas; kwargs...)

# The closure of a propagation that is given none, in the picture given: none for the sums of fermions, which are
# truncated; that of a Pauli sum is in propagation/paulis.jl.
defaultclosure(::Union{MajoranaCache,DiracCache}, heisenberg) = nothing

# Whether a propagation is in the Heisenberg picture: a sum of strings has to be given the picture, and a Dirac sum,
# which propagates in the Schrödinger picture alone, need not be.
function givenpicture(::PatchCache, heisenberg)
    if heisenberg === nothing
        throw(ArgumentError("propagate! needs the picture: heisenberg=true for an operator, heisenberg=false for a " *
                            "state"))
    end
    return heisenberg
end

function givenpicture(::DiracCache, heisenberg)
    if heisenberg === nothing
        return false
    end
    return heisenberg
end

# A propagation keeps the workers of PauliPropagation on its threads from the first gate to the last, so that the
# tasks of a gate start at once instead of waking a thread each.
PropagationBase._withworkers(::PatchworkStorage, f::F) where {F} = PropagationBase.withworkers(f)


## Applying a gate to a sum of strings

"""
    applytoall!(gate, cache::PropagationCache, args...; heisenberg, closure=nothing, thread=true)

Applies a gate of PauliPropagation to a Pauli sum, or of MajoranaPropagation to a Majorana sum, with its parameter in
`args` as `propagate!` prepared them for the picture `heisenberg`, to every string of the sum of the cache: the new
coefficient of a string is the sum over the strings whose images under the gate hold it of their coefficients times
their weights there, the transpose of PauliPropagation's step. Only the patches the gate changes are written, and in
the Heisenberg picture with a closure the patches its estimates reach. A string the gate reads outside the patches is
closed by `closure` or truncated; with `heisenberg`, a string it makes outside passes its coefficient on to the strings
of the closure's estimate, or is truncated.

An imaginary gate exp(-τO/2) takes the state ρ, which the sum holds, to exp(-τO/2) ρ exp(-τO/2), and the sum is then
divided by the coefficient of the identity, as PauliPropagation does. The identity takes in the strings of O, which
should be strings of the sum; outside the patches they are closed or truncated like any other string. For a Pauli
rotation about G, strings that share no qubit with G take in GP, and the closure gives GP the product ⟨G⟩⟨P⟩ where it
keeps none of G's qubits and conditions them on none of the string's, which leaves the string as it is; the truncation
gives GP the value 0.
"""
function applytoall!(gate::Gate, cache::PatchCache, args...; heisenberg::Bool, closure=nothing,
    thread::Bool=true, kwargs...)

    applygate!(cache, GateMap(gate, args, mainsum(cache); heisenberg); heisenberg, closure, thread)
    return cache
end

# Applies the map of a gate to every string of the sum of the cache: the new coefficient of a string is the sum over
# the strings whose images under the gate hold it of their coefficients times their weights there. Only the patches the
# gate changes are written. A string the gate reads outside the patches is closed by `closure` or truncated; with
# `heisenberg`, those it reads are zero, and a string it makes outside the patches passes its coefficient on to the
# strings the closure estimates it by, which may lie on patches the gate leaves as they are. After an imaginary gate
# the sum is divided by the coefficient of the identity.
function applygate!(cache::PatchCache, gate_map::GateMap; heisenberg::Bool, closure, thread::Bool)
    patchwork_sum = mainsum(cache)
    changes = changedpatches(patchwork_sum, gate_map)

    # a gate on one target that leaves the identity as it is mixes the letters on its target, in place
    if length(gate_map.targets) == 1 && leavesuntouched(gate_map)
        matrix = lettermatrix(gate_map)
        foreachitem(changes, thread) do patch_index, _
            inplacegate!(patchwork_sum, patch_index, gate_map.target_mask, matrix)
        end
        return cache
    end

    # the conditional closure reads its conditional expectations from the propagated sum, which holds a state in the
    # Schrödinger picture alone
    if heisenberg && closure isa ConditionalClosure
        throw(ArgumentError("the conditional closure reads the propagated sum as a state, which it holds with " *
                            "heisenberg=false"))
    end

    markchanges!(cache, (changes,))

    # in the Schrödinger picture a string read outside the patches is closed; in the Heisenberg picture it is zero, and
    # a string made outside the patches passes its coefficient on to the strings of its estimate
    input_closure = heisenberg ? nothing : closure
    foreachitem(changes, thread) do patch_index, task
        aux_block = fill!(cache.aux_blocks[patch_index], 0)
        pullpatch!(aux_block, cache, patch_index, gate_map, input_closure, task)
    end
    estimated = Int[]
    if heisenberg && closure !== nothing
        pushoutside!(cache, gate_map, closure, estimated)
    end

    # the identity is the one string of the first patch, which an imaginary gate changes like every other
    if gate_map.imaginary
        inverse = 1 / cache.aux_blocks[1][1]
        for patch_index in changes
            cache.aux_blocks[patch_index] .*= inverse
        end
    end

    exchangeblocks!(cache, (changes, estimated))
    return cache
end

# The patches the gate changes, from the largest to the smallest: those that hold one of its targets, and all of them
# unless the gate leaves a patch that shares no target with it as it is.
function changedpatches(patchwork_sum, gate_map::GateMap)
    if leavesuntouched(gate_map)
        changes = reduce(vcat, (patchwork_sum.cover.patches_with[target] for target in gate_map.targets); init=Int[])
    else
        changes = collect(eachindex(patchwork_sum.cover.patches))
    end
    return unique!(sort!(changes; rev=true))
end
