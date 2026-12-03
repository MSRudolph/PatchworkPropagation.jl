# Checks of the Pauli sums of PatchworkPropagation: (1) a sum holding every string against the exact state, through
# random circuits of Pauli rotations with any letters, parametrized and frozen; (2) a sum holding every string against
# PauliPropagation's own propagation of a PauliSum, in both pictures; (3) the truncation and the conditional closure of
# rotations with any letters against a reference that evaluates every branch from the definitions, one string at a time;
# (4) the interface of closures: a closure that defines only the estimates of single strings against the conditional
# closure it reproduces; (5) closures of one's own: one that knows the exact state keeps a sum of small patches exact,
# and one with fixed estimates gives the same ⟨O⟩ in both pictures.
#
#     julia --project=. test/paulis/check.jl
using PauliPropagation, Printf, Random
include(joinpath(@__DIR__, "..", "..", "src", "PatchworkPropagation.jl"))
using .PatchworkPropagation
import .PatchworkPropagation as S
include(joinpath(@__DIR__, "reference.jl"))

const LETTERS = (:X, :Y, :Z)

### Random circuits

# A rotation of a random circuit: its qubits, its letters (0, 1, 2 for X, Y, Z) and its angle.
struct Rotation
    qubits::Vector{Int}
    letters::Vector{Int}
    θ::Float64
end

gateof(rotation::Rotation) = PauliRotation([LETTERS[letter+1] for letter in rotation.letters], rotation.qubits)

# A random layer: rotations on single qubits, all on different qubits, or on disjoint groups of 1 to 3 connected qubits.
function randomlayer(rng, nqubits, edges; single::Bool)
    if single
        qubits = shuffle(rng, 1:nqubits)[1:rand(rng, 1:nqubits)]
        return [Rotation([qubit], [rand(rng, 0:2)], 2π * rand(rng)) for qubit in qubits]
    end

    free = trues(nqubits)
    rotations = Rotation[]
    for (qubit1, qubit2) in shuffle(rng, edges)
        if !(free[qubit1] && free[qubit2])
            continue
        end

        # sometimes a third qubit on a free neighbour, sometimes a single qubit
        group = [qubit1, qubit2]
        directed_edges = Iterators.flatten(((edge, reverse(edge)) for edge in edges))
        neighbours = [other for (qubit, other) in directed_edges if qubit == qubit2 && free[other] && other != qubit1]
        draw = rand(rng)
        if draw < 0.3 && !isempty(neighbours)
            push!(group, rand(rng, neighbours))
        elseif draw < 0.4
            group = [qubit1]
        end
        free[group] .= false
        push!(rotations, Rotation(group, rand(rng, 0:2, length(group)), 2π * rand(rng)))
    end
    return rotations
end

# A random circuit of PauliPropagation with its parameters, and the same rotations in the order they act, given gate by
# gate, half of them frozen.
function randomcircuit(rng, nqubits, edges, nlayers)
    circuit = Gate[]
    thetas = Float64[]
    order = Rotation[]
    for layer_number in 1:nlayers
        layer = randomlayer(rng, nqubits, edges; single=isodd(layer_number))
        append!(order, layer)
        for rotation in layer
            if rand(rng) < 0.5
                push!(circuit, freeze(gateof(rotation), rotation.θ))
            else
                push!(circuit, gateof(rotation))
                push!(thetas, rotation.θ)
            end
        end
    end
    return circuit, thetas, order
end

### The exact state

# ψ ← exp(-iθG/2) ψ, with the qubit q at bit q - 1 of the index
function rotate!(ψ::Vector{ComplexF64}, rotation::Rotation)
    cosine, sine = cos(rotation.θ / 2), sin(rotation.θ / 2)
    gψ = zero(ψ)
    for basis in 0:length(ψ)-1
        flipped, amplitude = act(basis, rotation.qubits, rotation.letters)
        gψ[flipped+1] += amplitude * ψ[basis+1]
    end

    ψ .= cosine .* ψ .- im * sine .* gψ
    return ψ
end

function expectation(ψ::Vector{ComplexF64}, qubits, letters)
    total = 0.0im
    for basis in 0:length(ψ)-1
        flipped, amplitude = act(basis, qubits, letters)
        total += conj(ψ[flipped+1]) * amplitude * ψ[basis+1]
    end
    return real(total)
end

const EDGES6 = [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 1), (2, 5)]

function exactcheck(say)
    rng = Xoshiro(7)
    nqubits = 6
    worst = 0.0
    for _ in 1:3
        circuit, thetas, order = randomcircuit(rng, nqubits, EDGES6, 8)
        psum = zerostate!(PatchworkPauliSum(nqubits, [1:nqubits]))
        propagate!(circuit, psum, thetas; heisenberg=false)

        ψ = zeros(ComplexF64, 2^nqubits)
        ψ[1] = 1
        foreach(rotation -> rotate!(ψ, rotation), order)

        for (patch_index, patch_vector) in enumerate(psum.blocks), (index, value) in enumerate(patch_vector)
            worst = max(worst, abs(value - expectation(ψ, stringof(psum, patch_index, index - 1)...)))
        end
    end
    say("exact: $nqubits qubits, all $(4^nqubits) strings held, 3 random circuits of 8 layers in the Schrödinger " *
        "picture, against the state vector: largest difference " * @sprintf("%.2e", worst))
    return worst
end

# Every coefficient of a sum holding all strings against PauliPropagation's PauliSum, from the same random operator.
function paulisumcheck(say)
    rng = Xoshiro(5)
    nqubits = 5
    worst = 0.0
    for heisenberg in (true, false), _ in 1:3
        circuit, thetas, _ = randomcircuit(rng, nqubits, EDGES6[1:4], 8)
        operator = PauliSum(nqubits)
        psum = PatchworkPauliSum(nqubits, [1:nqubits])
        for term in 0:4^nqubits-1
            coeff = randn(rng)
            symbols = [(:I, :X, :Y, :Z)[(term>>(2k))&3+1] for k in 0:nqubits-1]
            add!(operator, PauliString(nqubits, symbols, 1:nqubits, coeff))
            add!(psum, PauliString(nqubits, symbols, 1:nqubits, coeff))
        end

        expected = propagate(circuit, operator, thetas; heisenberg, min_abs_coeff=0)
        propagate!(circuit, psum, thetas; heisenberg)
        for (term, coeff) in zip(paulis(expected), coefficients(expected))
            worst = max(worst, abs(getcoeff(psum, term) - coeff))
        end
        worst = max(worst, abs(overlapwithzero(psum) - overlapwithzero(expected)))
    end
    say("PauliSum: $nqubits qubits, all strings held, a random operator through 3 random circuits in each picture, " *
        "against propagate of PauliPropagation: largest difference " * @sprintf("%.2e", worst))
    return worst
end

### The reference

# The patch vectors of the sum after the rotations `rotations` at once, from the patch vectors `old_patch_vectors`.
function referencelayer(psum, old_patch_vectors, rotations, closure)
    T = eltype(psum.cover.patches)
    oldvalue(x_mask, z_mask) = valuein(psum, old_patch_vectors, x_mask, z_mask)
    new_patch_vectors = deepcopy(old_patch_vectors)

    for (patch_index, patch) in enumerate(psum.cover.patches), offset in 0:3^count_ones(patch)-1
        qubits, letters = stringof(psum, patch_index, offset)
        x_mask, z_mask = zero(T), zero(T)
        for (qubit, letter) in zip(qubits, letters)
            if letter <= 1
                x_mask |= S.bitof(T, qubit)
            end
            if letter >= 1
                z_mask |= S.bitof(T, qubit)
            end
        end

        # the branches of U†PU, rotation after rotation
        branches = [(1.0, x_mask, z_mask, Vector{Int}[])]
        for rotation in rotations
            next_branches = similar(branches, 0)
            for (coeff, branch_x, branch_z, added) in branches
                phase = 1.0 + 0im
                product_x, product_z = branch_x, branch_z
                for (qubit, letter) in zip(rotation.qubits, rotation.letters)
                    bit = S.bitof(T, qubit)
                    branch_letter = pauliof((branch_x & bit) != 0, (branch_z & bit) != 0)
                    letter_phase, product_letter = PRODUCT[letter+2, branch_letter+1]
                    phase *= letter_phase
                    product_x = product_letter in (1, 2) ? product_x | bit : product_x & ~bit
                    product_z = product_letter in (2, 3) ? product_z | bit : product_z & ~bit
                end
                if abs(imag(phase)) > 0.5
                    # anticommuting: i G P is real
                    push!(next_branches, (coeff * cos(rotation.θ), branch_x, branch_z, added))
                    new_added = [added; [sort([qubit for qubit in rotation.qubits if (patch >> (qubit - 1)) & 1 == 0])]]
                    push!(next_branches, (coeff * sin(rotation.θ) * real(im * phase), product_x, product_z, new_added))
                else
                    push!(next_branches, (coeff, branch_x, branch_z, added))
                end
            end
            branches = next_branches
        end

        total = 0.0
        for (coeff, branch_x, branch_z, added) in branches
            value = oldvalue(branch_x, branch_z)
            if value === nothing
                value = closure === nothing ? 0.0 : closedreference(psum, oldvalue, closure, branch_x, branch_z, added)
            end
            total += coeff * value
        end
        new_patch_vectors[patch_index][offset+1] = total
    end
    return new_patch_vectors
end

function referencecheck(say)
    rng = Xoshiro(11)
    # a ring of six with a tail of three and a chord
    nqubits = 9
    edges = [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 1), (4, 7), (7, 8), (8, 9), (2, 8)]
    worst = 0.0
    cases = 0
    for patches in (connectedpatches(edges, 2), connectedpatches(edges, 3),
        [connectedpatches(edges, 3); [[1, 2, 3, 4, 5, 6]]])
        for closure in (nothing, ConditionalClosure(edges; depth=0), ConditionalClosure(edges; depth=1),
            ConditionalClosure(edges; depth=3), ConditionalClosure(edges; depth=2, keepadded=false))
            psum = PatchworkPauliSum(nqubits, patches)
            # a random state of the sum: exact layers from |0…0⟩ would leave many coefficients at zero
            for patch_vector in psum.blocks
                patch_vector .= 0.6 .* (2 .* rand(rng, length(patch_vector)) .- 1)
            end
            psum.blocks[1][1] = 1

            for _ in 1:4
                rotations = randomlayer(rng, nqubits, edges; single=false)
                # the rotations one after the other, as `propagate!` applies them
                expected = deepcopy(psum.blocks)
                for rotation in rotations
                    expected = referencelayer(psum, expected, [rotation], closure)
                end
                circuit = [gateof(rotation) for rotation in rotations]
                thetas = [rotation.θ for rotation in rotations]
                propagate!(circuit, psum, thetas; heisenberg=false, closure)
                worst = max(worst, largest(psum.blocks, expected))
                cases += 1
            end
        end
    end
    say("reference: $cases random sets of rotations on 1-3 qubits of 9 qubits (ℓ = 2, 3, 3 with a ring of six), " *
        "truncated and closed at depth 0-3 keeping or closing the added qubits: largest difference " *
        @sprintf("%.2e", worst))
    return worst
end

### The interface of closures

# A ring of ten qubits with its bonds in two classes of disjoint bonds, and one cycle of a Floquet circuit on it: RX and
# RZ on every qubit, then RZZ on one class, for each class.
const RING = [(qubit, qubit + 1) for qubit in 1:9] ∪ [(1, 10)]

function ringcycle()
    circuit = Gate[]
    for class in (RING[1:2:end], RING[2:2:end])
        append!(circuit, [PauliRotation(:X, qubit, 0.52) for qubit in 1:10])
        append!(circuit, [PauliRotation(:Z, qubit, 0.11) for qubit in 1:10])
        append!(circuit, [PauliRotation([:Z, :Z], collect(edge), π / 3) for edge in class])
    end
    return circuit
end

# A closure that is only callable string by string, with the estimates of the closure it holds.
struct StringClosure{C}
    closure::C
end

(closure::StringClosure)(term, outside, psum) = closure.closure(term, outside, psum)

function closurecheck(say)
    circuit = ringcycle()
    start() = zerostate!(PatchworkPauliSum(10, RING, 3))

    shapes = 0.0
    for closure in (ConditionalClosure(RING), ConditionalClosure(RING; depth=1, keepadded=false))
        shaped = propagate!(circuit, start(); heisenberg=false, closure)
        strings = propagate!(circuit, start(); heisenberg=false, closure=StringClosure(closure))
        shapes = max(shapes, largest(shaped.blocks, strings.blocks))
    end

    say("closures, a ring of 10 qubits, ℓ=3: one cycle string by string against the shape " *
        @sprintf("%.2e (nearest 3, nearest 1 closing the added qubits)", shapes))
    return shapes
end

### (5) Closures of one's own

# the qubits and letters (0, 1, 2 for X, Y, Z) of a Pauli string of PauliPropagation
function lettersof(term, nqubits)
    qubits = [qubit for qubit in 1:nqubits if S.getpauli(term, qubit) != 0]
    return qubits, [Int(S.getpauli(term, qubit)) - 1 for qubit in qubits]
end

# A closure that knows the exact state: a string outside the sum is the identity times its expectation in the state
# vector the closure holds, which the check keeps at the state before every gate.
struct OracleClosure
    ψ::Vector{ComplexF64}
end

(closure::OracleClosure)(term, outside, psum) =
    [(zero(term), expectation(closure.ψ, lettersof(term, nqubits(psum))...))]

# A closure with fixed estimates: a string outside the sum is half the string without its letters on the gate's qubits
# beyond the patch.
halfclosure(term, outside, psum) = [(foldl((string, qubit) -> S.setpauli(string, 0, qubit), outside; init=term), 0.5)]

function ownclosurecheck(say)
    rng = Xoshiro(11)
    nqubits = 6
    small() = PatchworkPauliSum(nqubits, EDGES6, 2)

    # the connected sets of at most 2 qubits, whose strings rotations on up to 3 qubits take outside, gate by gate
    exact = 0.0
    for _ in 1:3
        _, _, order = randomcircuit(rng, nqubits, EDGES6, 8)
        psum = zerostate!(small())
        oracle = OracleClosure(zeros(ComplexF64, 2^nqubits))
        oracle.ψ[1] = 1
        for rotation in order
            propagate!([gateof(rotation)], psum, [rotation.θ]; heisenberg=false, closure=oracle)
            rotate!(oracle.ψ, rotation)
        end
        for (patch_index, patch_vector) in enumerate(psum.blocks), (index, value) in enumerate(patch_vector)
            exact = max(exact, abs(value - expectation(oracle.ψ, stringof(psum, patch_index, index - 1)...)))
        end
    end

    # ⟨O⟩ of a random operator: in the state propagated forwards against the operator propagated backwards in |0…0⟩
    pictures = 0.0
    for _ in 1:3
        circuit, thetas, _ = randomcircuit(rng, nqubits, EDGES6, 8)
        observable = small()
        foreach(patch_vector -> patch_vector .= randn(rng, length(patch_vector)), observable.blocks)
        state = propagate!(circuit, zerostate!(small()), thetas; heisenberg=false, closure=halfclosure)
        backward = propagate!(circuit, copy(observable), thetas; heisenberg=true, closure=halfclosure)
        pictures = max(pictures, abs(scalarproduct(observable, state) - scalarproduct(backward, zerostate!(small()))))
    end

    say("closures of one's own, $nqubits qubits, ℓ=2, 3 random circuits of 8 layers each: one knowing the exact " *
        @sprintf("state against the state vector %.2e; one of fixed estimates, ⟨O⟩ from both pictures %.2e", exact,
            pictures))
    return max(exact, pictures)
end

say(line) = (println(line); flush(stdout))
worst = maximum(check(say) for check in (exactcheck, paulisumcheck, referencecheck, closurecheck, ownclosurecheck))
say(@sprintf("largest difference over all checks: %.2e", worst))
if worst >= 1e-12
    error("a check differs by more than 1e-12")
end
