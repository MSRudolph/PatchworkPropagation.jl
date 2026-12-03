# Checks that a PatchworkPauliSum behaves as a Pauli sum of PauliPropagation: (1) every function on Pauli sums gives on
# it what it gives on a PauliSum holding the same strings, from reading and writing strings in all the forms of
# PauliPropagation through iteration, the primitives and the algebra to the overlaps with states, and strings outside
# the patches keep coefficient zero; (2) the patches as a truncation: in both pictures, a sum that truncates outside
# its patches against PauliPropagation's own propagation of a PauliSum with the strings outside those patches
# truncated after every gate, with and without its truncations by coefficient and weight, and ⟨O⟩ from the two
# pictures against each other; (3) the closure by default: a state in a sum that keeps its topology is closed as with
# the conditional closure of that topology given, in a cache and in a copy too, and a sum of patches given as a list
# is truncated unless it is given a topology; (4) the propagation cache: it holds the sum and propagates it in place,
# and propagating it again and again gives what propagating the sum gives, on one thread or several; (5) the wide
# Pauli strings of PauliPropagation on 74 qubits.
#
#     julia --project=. test/paulis/interfacecheck.jl
using PauliPropagation, Printf, Random, LinearAlgebra
using PauliPropagation: PropagationBase
include(joinpath(@__DIR__, "..", "..", "src", "PatchworkPropagation.jl"))
using .PatchworkPropagation
import .PatchworkPropagation as S

const LETTERS = (:X, :Y, :Z)

# a ring of seven qubits with a chord
const NQ = 7
const EDGES = [[(qubit, qubit + 1) for qubit in 1:NQ-1]; [(1, NQ), (2, 5)]]

failures = String[]
function check(name, ok::Bool)
    if !ok
        push!(failures, name)
    end
    println(rpad(name, 84), ok ? "ok" : "FAILED")
end
check(name, difference::Real, tolerance=1e-12) = check(@sprintf("%s (%.1e)", name, difference), difference <= tolerance)

# the largest difference between two Pauli sums over the strings of both
function difference(a, b)
    worst = 0.0
    for (term, coeff) in a
        worst = max(worst, abs(coeff - getcoeff(b, term)))
    end
    for (term, coeff) in b
        worst = max(worst, abs(coeff - getcoeff(a, term)))
    end
    return worst
end

# a random string on the qubits of the patch `patch_index` of the sum
function randomstring(rng, psum, patch_index, coeff)
    qubits = S.qubitsof(psum.cover.patches[patch_index])
    return PauliString(NQ, [rand(rng, LETTERS) for _ in qubits], qubits, coeff)
end

# X and Z exchanged on every qubit, which keeps a string on its patch
function swapxz(term)
    for qubit in 1:NQ
        pauli = getpauli(term, qubit)
        if pauli == 1
            term = setpauli(term, 3, qubit)
        elseif pauli == 3
            term = setpauli(term, 1, qubit)
        end
    end
    return term
end

### (1) The functions on Pauli sums

function interfacechecks()
    rng = Xoshiro(3)
    psum = PatchworkPauliSum(NQ, EDGES, 3)
    reference = PauliSum(NQ)
    for patch_index in 2:length(psum.cover.patches), _ in 1:2
        pstr = randomstring(rng, psum, patch_index, randn(rng))
        set!(psum, pstr.term, pstr.coeff)
        set!(reference, pstr.term, pstr.coeff)
    end
    set!(psum, 0, 0.7)
    set!(reference, 0, 0.7)

    # the strings, their order and their types
    all_terms = collect(paulis(psum))
    check("length, terms and coefficients agree", length(all_terms) == length(psum) == length(coefficients(psum)))
    check("every string once", allunique(all_terms))
    check("term type is that of PauliPropagation",
        eltype(all_terms) == paulitype(psum) == PropagationBase.termtype(psum) == PauliPropagation.getinttype(NQ))
    check("coefficient type and qubits",
        coefftype(psum) == Float64 && nqubits(psum) == NQ && PropagationBase.nsites(psum) == NQ)
    check("iteration in the order of the coefficients",
        all(getcoeff(psum, term) == coeff for (term, coeff) in zip(paulis(psum), coefficients(psum))))
    check("iteration gives the pairs of the PauliSum", difference(psum, reference))
    check("== and ≈ with the PauliSum", psum == reference && reference == psum && psum ≈ reference)
    check("PauliSum and VectorPauliSum from the sum", max(difference(PauliSum(psum), reference),
        difference(VectorPauliSum(psum), reference)))
    check("topaulistrings", length(topaulistrings(psum)) == length(psum) &&
        all(getcoeff(reference, pauli_string.term) == pauli_string.coeff for pauli_string in topaulistrings(psum)))

    # reading and writing in the forms of PauliPropagation
    pstr = randomstring(rng, psum, 7, 0.0)
    symbols = [LETTERS[getpauli(pstr.term, qubit)] for qubit in S.qubitsof(psum.cover.patches[7])]
    check("getcoeff by integer, PauliString, symbols and symbol",
        getcoeff(psum, pstr.term) == getcoeff(psum, pstr) == getcoeff(psum, symbols, S.qubitsof(psum.cover.patches[7])) ==
        getcoeff(reference, pstr.term) && getcoeff(psum, :Z, 3) == getcoeff(reference, :Z, 3))
    other = PauliSum(NQ)
    add!(other, [:X, :Y], [2, 3], 0.25)
    add!(other, :Z, 6, -0.5)
    for pauli_sum in (psum, reference)
        add!(pauli_sum, :X, 2, 0.5)
        add!(pauli_sum, [:Z, :Z], [1, 2], 0.25)
        add!(pauli_sum, PauliString(NQ, :Y, 4, 0.125))
        add!(pauli_sum, other)
        set!(pauli_sum, symboltoint(NQ, [:X, :X], [6, 7]), 1.5)
        delete!(pauli_sum, symboltoint(NQ, :Z, 5))
    end
    check("add! and set! in every form, delete!", difference(psum, reference))

    # strings outside the patches: four neighbouring qubits make no patch at ℓ = 3
    far = symboltoint(NQ, [:Z, :Z, :Z, :Z], [1, 2, 3, 4])
    check("a string outside the patches has coefficient zero", getcoeff(psum, far) == 0)
    copied = deepcopy(psum)
    set!(copied, far, 0.0)
    add!(copied, far, 0)
    check("setting or adding zero outside leaves the sum", copied == psum)
    check("setting or adding anything else outside is an error",
        (try set!(copied, far, 1.0); false catch e; e isa ArgumentError end) &&
        (try add!(copied, PauliString(NQ, [:Z, :Z, :Z, :Z], [1, 2, 3, 4])); false catch e; e isa ArgumentError end))

    # the primitives
    transformed = [deepcopy(original) for original in (psum, reference)]
    for pauli_sum in transformed
        mult!(pauli_sum, 2.0)
        mapcoeffs!(coeff -> coeff^3 - coeff / 2, pauli_sum)
        mapcoeffsbypair!((term, coeff) -> coeff * (1 + countweight(term)), pauli_sum)
    end
    check("mult!, mapcoeffs!, mapcoeffsbypair!", difference(transformed[1], transformed[2]))
    # every string with a place is a term of the sum, its coefficient zero or not
    check("mapcoeffs! acts on every place", all(==(1), coefficients(mapcoeffs!(coeff -> coeff + 1, similar(psum)))))
    check("mapterms! within the patches",
        difference(mapterms!(swapxz, deepcopy(psum)), mapterms!(swapxz, deepcopy(reference))))
    check("filter!, filterterms!, filtercoeffs!", max(
        difference(filter!((term, coeff) -> countweight(term) <= 2, deepcopy(psum)),
            filter!((term, coeff) -> countweight(term) <= 2, deepcopy(reference))),
        difference(filterterms!(term -> getpauli(term, 1) != 3, deepcopy(psum)),
            filterterms!(term -> getpauli(term, 1) != 3, deepcopy(reference))),
        difference(filtercoeffs!(coeff -> coeff > 0, deepcopy(psum)),
            filtercoeffs!(coeff -> coeff > 0, deepcopy(reference)))))
    check("truncate! by coefficient, relative coefficient, weight and function", max(
        difference(truncate!(deepcopy(psum); min_abs_coeff=0.5), truncate!(deepcopy(reference); min_abs_coeff=0.5)),
        difference(truncate!(deepcopy(psum); min_rel_coeff=0.2), truncate!(deepcopy(reference); min_rel_coeff=0.2)),
        difference(truncate!(deepcopy(psum); max_weight=2), truncate!(deepcopy(reference); max_weight=2)),
        difference(truncate!(deepcopy(psum); customtruncfunc=(term, coeff) -> getpauli(term, 2) == 1),
            truncate!(deepcopy(reference); customtruncfunc=(term, coeff) -> getpauli(term, 2) == 1))))
    check("mapreduce, mapreducecoeffs, maxabscoeff, norm", max(
        abs(mapreduce((term, coeff) -> coeff * countweight(term), +, psum) -
            mapreduce((term, coeff) -> coeff * countweight(term), +, reference)),
        abs(mapreducecoeffs(abs2, +, psum) - mapreducecoeffs(abs2, +, reference)),
        abs(maxabscoeff(psum) - maxabscoeff(reference)), abs(norm(psum) - norm(reference)),
        abs(norm(psum, 1) - norm(reference, 1))))
    check("sortterms!, merge", sortterms!(deepcopy(psum)) == psum && merge(psum) == psum)

    # the algebra
    pstr = PauliString(NQ, [:X, :Z], [3, 4], 0.3)
    check("+, - and * with sums, strings and numbers", max(
        difference(psum + other, reference + other), difference(psum - other, reference - other),
        difference(psum + pstr, reference + pstr), difference(psum - pstr, reference - pstr),
        difference(2 * psum, 2 * reference), difference(psum * 3, reference * 3), difference(psum / 4, reference / 4)))
    check("conj, similar, emptylike, empty!", conj(psum) == psum && all(iszero, coefficients(similar(psum))) &&
        all(iszero, coefficients(emptylike(psum))) && length(similar(psum)) == length(psum) &&
        all(iszero, coefficients(empty!(deepcopy(psum)))))
    copied = deepcopy(psum)
    copied.blocks[2][1] += 1
    target = similar(psum)
    check("deepcopy is independent, copy! copies", copied != psum && copy!(target, psum) == psum)
    check("convertcoefftype", coefftype(convertcoefftype(Float32, psum)) == Float32 &&
        difference(convertcoefftype(Float32, psum), reference) < 1e-6)

    # the overlaps
    bigger = PatchworkPauliSum(NQ, EDGES, 4)
    add!(bigger, psum)
    check("overlaps with |0⟩, |+⟩, a basis state and I/2^n", max(
        abs(overlapwithzero(psum) - overlapwithzero(reference)),
        abs(overlapwithplus(psum) - overlapwithplus(reference)),
        abs(overlapwithcomputational(psum, [1, 3, 4]) - overlapwithcomputational(reference, [1, 3, 4])),
        abs(overlapwithmaxmixed(psum) - overlapwithmaxmixed(reference))))
    check("scalarproduct with PauliSum, PauliString and a sum of other patches", max(
        abs(scalarproduct(psum, other) - scalarproduct(reference, other)),
        abs(scalarproduct(other, psum) - scalarproduct(other, reference)),
        abs(scalarproduct(psum, pstr) - scalarproduct(reference, pstr)),
        abs(scalarproduct(psum, bigger) - scalarproduct(reference, reference)),
        abs(scalarproduct(psum, psum) - scalarproduct(reference, reference)),
        abs(overlapwithpaulisum(psum, other) - overlapwithpaulisum(reference, other))))
    return
end

### (2) The patches as a truncation, in both pictures

# a random circuit of rotations about one to three neighbouring qubits with any letters, and its angles
function randomcircuit(rng, ngates)
    circuit = PauliRotation[]
    for _ in 1:ngates
        qubit1, qubit2 = rand(rng, EDGES)
        if rand(rng) < 0.3
            qubits = [qubit1]
        elseif rand(rng) < 0.7
            qubits = [qubit1, qubit2]
        else
            qubits = unique([qubit1, qubit2, mod1(qubit2 + 1, NQ)])
        end
        push!(circuit, PauliRotation([rand(rng, LETTERS) for _ in qubits], qubits))
    end
    return circuit, 2π .* rand(rng, ngates)
end

function truncationchecks()
    rng = Xoshiro(5)
    circuit, thetas = randomcircuit(rng, 60)
    observable = PauliString(NQ, [:Z, :X], [2, 3])
    for ℓ in (2, 3), (name, kwargs) in (("", (;)), (", min_abs_coeff 0.01", (; min_abs_coeff=0.01)),
        (", max_weight 2", (; max_weight=2)))
        layout = PatchworkPauliSum(NQ, EDGES, ℓ)
        outside(term, coeff) = S.locate(layout, term)[1] == 0

        # Heisenberg: the observable backwards
        operator = propagate!(circuit, add!(PatchworkPauliSum(NQ, EDGES, ℓ), observable), thetas; heisenberg=true,
            kwargs...)
        expected = propagate(circuit, PauliSum(observable), thetas; min_abs_coeff=0, customtruncfunc=outside, kwargs...)
        check("Heisenberg, ℓ=$ℓ$name, against PauliPropagation", difference(operator, expected))

        # Schrödinger: |0…0⟩ on the patches forwards, truncated
        state = propagate!(circuit, zerostate!(PatchworkPauliSum(NQ, EDGES, ℓ)), thetas; heisenberg=false,
            closure=nothing, kwargs...)
        expected = propagate(circuit, PauliSum(zerostate!(PatchworkPauliSum(NQ, EDGES, ℓ))), thetas; heisenberg=false,
            min_abs_coeff=0, customtruncfunc=outside, kwargs...)
        check("Schrödinger, ℓ=$ℓ$name, against PauliPropagation", difference(state, expected))

        # truncation is the same map in both pictures, transposed, so ⟨O⟩ agrees
        if isempty(kwargs)
            check("⟨O⟩ from both pictures, ℓ=$ℓ", abs(overlapwithzero(operator) - scalarproduct(state, observable)))
        end
    end

    throws_error = try
        propagate!(circuit, add!(PatchworkPauliSum(NQ, EDGES, 3), observable), thetas; heisenberg=true,
            closure=ConditionalClosure(EDGES))
        false
    catch e
        e isa ArgumentError
    end
    check("the conditional closure in the Heisenberg picture is an error", throws_error)

    throws_error = try
        propagate!(circuit, add!(PatchworkPauliSum(NQ, EDGES, 3), observable), thetas)
        false
    catch e
        e isa ArgumentError
    end
    check("propagating without the picture is an error", throws_error)
    return
end

### (3) The closure by default

function defaultclosurechecks()
    rng = Xoshiro(11)
    circuit, thetas = randomcircuit(rng, 40)
    state() = zerostate!(PatchworkPauliSum(NQ, EDGES, 3))
    closed = propagate!(circuit, state(), thetas; heisenberg=false, closure=ConditionalClosure(EDGES))
    truncated = propagate!(circuit, state(), thetas; heisenberg=false, closure=nothing)
    check("the closed state differs from the truncated one", difference(closed, truncated) > 1e-3)

    check("a state closes by default, against the closure of its topology",
        difference(propagate!(circuit, state(), thetas; heisenberg=false), closed))
    check("a copy closes by default alike", difference(propagate(circuit, state(), thetas; heisenberg=false), closed))

    cache = PropagationCache(state())
    propagate!(circuit[1:20], cache, thetas[1:20]; heisenberg=false)
    propagate!(circuit[21:40], cache, thetas[21:40]; heisenberg=false)
    check("a cache closes by default alike, in two calls", difference(mainsum(cache), closed))

    patches = connectedpatches(EDGES, 3; nqubits=NQ)
    listed = propagate!(circuit, zerostate!(PatchworkPauliSum(NQ, patches)), thetas; heisenberg=false)
    check("patches given as a list truncate by default", difference(listed, truncated))
    listed = propagate!(circuit, zerostate!(PatchworkPauliSum(NQ, patches; topology=EDGES)), thetas; heisenberg=false)
    check("patches given as a list with a topology close by default", difference(listed, closed))
    return
end

### (4) The propagation cache

function cachechecks()
    rng = Xoshiro(9)
    circuit, thetas = randomcircuit(rng, 40)
    psum = zerostate!(PatchworkPauliSum(NQ, EDGES, 3))
    cache = PropagationCache(psum)
    check("the cache holds the sum", mainsum(cache) === psum && extractsum!(cache) === psum &&
        length(cache) == length(psum) && collect(cache) == collect(psum) && coefftype(cache) == Float64 &&
        numcoefftype(cache) == Float64 && PropagationBase.termtype(cache) == PropagationBase.termtype(psum))

    reference = copy(psum)
    closure = ConditionalClosure(EDGES)
    for _ in 1:3
        propagate!(circuit, cache, thetas; heisenberg=false, closure)
        propagate!(circuit, reference, thetas; heisenberg=false, closure)
    end
    propagate!(circuit, cache, thetas; heisenberg=false, closure)
    propagate!(circuit, reference, thetas; heisenberg=false, closure)
    check("a cache propagated four times, against the sum (closed)", difference(psum, reference))

    single = propagate(circuit, reference, thetas; heisenberg=false, closure, thread=false)
    several = propagate(circuit, reference, thetas; heisenberg=false, closure)
    check("one thread against several", difference(single, several))

    observable = add!(PatchworkPauliSum(NQ, EDGES, 3), PauliString(NQ, :Y, 4))
    expected = propagate(circuit, observable, thetas; heisenberg=true)
    check("a cache in the Heisenberg picture, against the sum",
        difference(mainsum(propagate!(circuit, PropagationCache(observable), thetas; heisenberg=true)), expected))
    return
end

### (5) Wide strings

function widechecks()
    nqubits = 74
    chain = [(qubit, qubit + 1) for qubit in 1:nqubits-1]
    psum = zerostate!(PatchworkPauliSum(nqubits, chain, 2))
    propagate!([PauliRotation(:X, 70, 0.3)], psum; heisenberg=false)
    check("74 qubits: term type, ⟨Z⟩ and the iteration",
        PropagationBase.termtype(psum) == PauliPropagation.getinttype(nqubits) &&
        abs(getcoeff(psum, :Z, 70) - cos(0.3)) < 1e-14 && getcoeff(psum, :Z, 69) == 1 &&
        all(getcoeff(psum, term) == coeff for (term, coeff) in psum))
    return
end

interfacechecks()
truncationchecks()
defaultclosurechecks()
cachechecks()
widechecks()
if !isempty(failures)
    error("$(length(failures)) checks failed: $(join(failures, "; "))")
end
println("all checks passed")
