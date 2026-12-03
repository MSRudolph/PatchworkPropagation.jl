# Checks of the imaginary rotations of the Pauli sums of PatchworkPropagation on the 3 × 3 square lattice: (1) a sum
# holding every string against the exact density matrix, through random circuits of imaginary and real Pauli rotations
# with any letters, given gate by gate, parametrized and frozen, from |0…0⟩ and from the maximally mixed state; (2) the
# same against PauliPropagation's own propagation of a PauliSum; (3) the truncation and the conditional closure of
# imaginary rotations, single and in groups on disjoint qubits, against a reference that evaluates every string from the
# definitions, from random coefficients, on several threads and with thread=false.
#
#     julia --project=. test/paulis/imaginarycheck.jl
using PauliPropagation, Printf, Random, SparseArrays, LinearAlgebra
include(joinpath(@__DIR__, "..", "..", "src", "PatchworkPropagation.jl"))
using .PatchworkPropagation
import .PatchworkPropagation as S
include(joinpath(@__DIR__, "reference.jl"))

const NX, NY = 3, 3
const NQ = NX * NY
const EDGES = rectangletopology(NX, NY)
const LETTERS = (:X, :Y, :Z)

### Random circuits

# A rotation of a random circuit: its qubits, its letters (0, 1, 2 for X, Y, Z), its parameter, and whether it is an
# imaginary rotation.
struct Rotation
    qubits::Vector{Int}
    letters::Vector{Int}
    θ::Float64
    imaginary::Bool
end

function gateof(rotation::Rotation)
    gate_type = rotation.imaginary ? ImaginaryPauliRotation : PauliRotation
    return gate_type([LETTERS[letter+1] for letter in rotation.letters], rotation.qubits)
end

function neighbours(qubit)
    forward = [qubit2 for (qubit1, qubit2) in EDGES if qubit1 == qubit]
    backward = [qubit1 for (qubit1, qubit2) in EDGES if qubit2 == qubit]
    return unique([forward; backward])
end

# Disjoint connected groups of 1 to 3 qubits, each grown from a random qubit in a random order.
function randomgroups(rng)
    free = trues(NQ)
    groups = Vector{Int}[]
    for qubit in shuffle(rng, 1:NQ)
        if !free[qubit]
            continue
        end

        group = [qubit]
        group_size = rand(rng, 1:3)
        while length(group) < group_size
            candidates = [other for member in group for other in neighbours(member) if free[other] && !(other in group)]
            if isempty(candidates)
                break
            end
            push!(group, rand(rng, candidates))
        end
        free[group] .= false
        push!(groups, group)
    end
    return groups
end

randomrotation(rng, group, imaginary) =
    Rotation(group, rand(rng, 0:2, length(group)), imaginary ? 1.6 * rand(rng) - 0.8 : 2π * rand(rng), imaginary)

# A random circuit of PauliPropagation with its parameters, and the same rotations in the order they act: groups of
# real rotations on disjoint qubits and groups of imaginary rotations on disjoint qubits, given gate by gate, half of
# the gates frozen.
function randomcircuit(rng, nlayers)
    circuit = Gate[]
    thetas = Float64[]
    order = Rotation[]
    for layer_number in 1:nlayers
        kind = layer_number % 3
        rotations = [randomrotation(rng, group, kind != 0) for group in randomgroups(rng) if rand(rng) < 0.7]
        if isempty(rotations)
            continue
        end

        for rotation in rotations
            if rand(rng) < 0.5
                push!(circuit, freeze(gateof(rotation), rotation.θ))
            else
                push!(circuit, gateof(rotation))
                push!(thetas, rotation.θ)
            end
        end
        append!(order, rotations)
    end
    return circuit, thetas, order
end

### The exact density matrix

function stringmatrix(qubits, letters)
    rows = Int[]
    values = ComplexF64[]
    for basis in 0:2^NQ-1
        flipped, amplitude = act(basis, qubits, letters)
        push!(rows, flipped + 1)
        push!(values, amplitude)
    end
    return sparse(rows, 1:2^NQ, values, 2^NQ, 2^NQ)
end

const IDENTITY = sparse(ComplexF64(1) * I, 2^NQ, 2^NQ)

# ρ ← exp(-τG/2) ρ exp(-τG/2) / tr for an imaginary rotation, ρ ← U ρ U† with U = exp(-iθG/2) for a real one
function apply!(ρ::Matrix{ComplexF64}, rotation::Rotation)
    G = stringmatrix(rotation.qubits, rotation.letters)
    if rotation.imaginary
        E = cosh(rotation.θ / 2) * IDENTITY - sinh(rotation.θ / 2) * G
        ρ .= E * ρ * E
        ρ ./= tr(ρ)
    else
        U = cos(rotation.θ / 2) * IDENTITY - im * sin(rotation.θ / 2) * G
        ρ .= U * ρ * U'
    end
    return ρ
end

# tr(ρ P) for the string P with the letters `letters` on `qubits`
function expectation(ρ::Matrix{ComplexF64}, qubits, letters)
    total = 0.0im
    for basis in 0:size(ρ, 1)-1
        flipped, amplitude = act(basis, qubits, letters)
        total += ρ[basis+1, flipped+1] * amplitude
    end
    return real(total)
end

function startingstates()
    zero_state = zeros(ComplexF64, 2^NQ, 2^NQ)
    zero_state[1, 1] = 1
    return (("|0…0⟩", zero_state, zerostate!), ("the maximally mixed state", Matrix{ComplexF64}(I, 2^NQ, 2^NQ) / 2^NQ,
        maxmixedstate!))
end

function exactcheck(say)
    rng = Xoshiro(3)
    worst = 0.0
    for (_, ρ0, start!) in startingstates(), _ in 1:2
        circuit, thetas, order = randomcircuit(rng, 9)
        psum = start!(PatchworkPauliSum(NQ, [1:NQ]))
        propagate!(circuit, psum, thetas; heisenberg=false)

        ρ = copy(ρ0)
        foreach(rotation -> apply!(ρ, rotation), order)

        for (patch_index, patch_vector) in enumerate(psum.blocks), (index, value) in enumerate(patch_vector)
            worst = max(worst, abs(value - expectation(ρ, stringof(psum, patch_index, index - 1)...)))
        end
        worst = max(worst, abs(psum.blocks[1][1] - 1))
    end
    say("exact: 3 × 3, all $(4^NQ) strings held, 4 random circuits of imaginary and real rotations from |0…0⟩ and " *
        "from the maximally mixed state, against the density matrix: largest difference " * @sprintf("%.2e", worst))
    return worst
end

# Every coefficient of a sum holding all strings against PauliPropagation's PauliSum, from the same state.
function paulisumcheck(say)
    rng = Xoshiro(4)
    worst = 0.0
    for (_, _, start!) in startingstates(), _ in 1:2
        circuit, thetas, _ = randomcircuit(rng, 9)
        state = PauliSum(NQ)
        if start! === zerostate!
            for subset in 0:2^NQ-1
                qubits = [qubit for qubit in 1:NQ if (subset >> (qubit - 1)) & 1 == 1]
                add!(state, PauliString(NQ, fill(:Z, length(qubits)), qubits, 1.0))
            end
        else
            add!(state, PauliString(NQ, :I, 1, 1.0))
        end

        expected = propagate(circuit, state, thetas; heisenberg=false, min_abs_coeff=0)
        psum = propagate!(circuit, start!(PatchworkPauliSum(NQ, [1:NQ])), thetas; heisenberg=false)
        for (term, coeff) in zip(paulis(expected), coefficients(expected))
            worst = max(worst, abs(getcoeff(psum, term) - coeff))
        end
        worst = max(worst, abs(overlapwithzero(psum) - overlapwithzero(expected)))
    end
    say("PauliSum: 3 × 3, all strings held, 4 random circuits of imaginary and real rotations from |0…0⟩ and from " *
        "the maximally mixed state, against propagate of PauliPropagation: largest difference " *
        @sprintf("%.2e", worst))
    return worst
end

### The reference

# The patch vectors of the sum after the imaginary rotation `rotation`, from the patch vectors `old_patch_vectors`.
function referenceimaginary(psum, old_patch_vectors, rotation::Rotation, closure)
    T = eltype(psum.cover.patches)
    oldvalue(x_mask, z_mask) = valuein(psum, old_patch_vectors, x_mask, z_mask)
    generator_x, generator_z = zero(T), zero(T)
    for (qubit, letter) in zip(rotation.qubits, rotation.letters)
        if letter <= 1
            generator_x |= S.bitof(T, qubit)
        end
        if letter >= 1
            generator_z |= S.bitof(T, qubit)
        end
    end
    normalization = cosh(rotation.θ) - sinh(rotation.θ) * oldvalue(generator_x, generator_z)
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

        # G P = phase × the string (product_x, product_z)
        phase = 1.0 + 0im
        product_x, product_z = x_mask, z_mask
        for (qubit, letter) in zip(rotation.qubits, rotation.letters)
            bit = S.bitof(T, qubit)
            string_letter = pauliof((x_mask & bit) != 0, (z_mask & bit) != 0)
            letter_phase, product_letter = PRODUCT[letter+2, string_letter+1]
            phase *= letter_phase
            product_x = product_letter in (1, 2) ? product_x | bit : product_x & ~bit
            product_z = product_letter in (2, 3) ? product_z | bit : product_z & ~bit
        end

        value = oldvalue(x_mask, z_mask)
        if abs(imag(phase)) > 0.5
            new_patch_vectors[patch_index][offset+1] = value / normalization
        else
            branch_value = oldvalue(product_x, product_z)
            if branch_value === nothing
                added = sort([qubit for qubit in rotation.qubits if (patch >> (qubit - 1)) & 1 == 0])
                if closure === nothing
                    branch_value = 0.0
                elseif length(added) == length(rotation.qubits) &&
                       (choices = referencechoices(psum, closure, product_x | product_z, [added]);
                        length(choices[1]) == length(added) && isempty(only(choices[4])))
                    # a string the generator shares no qubit with, none of them kept and none conditioning them: the
                    # product of the values of the string and of the generator
                    branch_value = value * oldvalue(generator_x, generator_z)
                else
                    branch_value = closedreference(psum, oldvalue, closure, product_x, product_z, [added])
                end
            end
            new_patch_vectors[patch_index][offset+1] =
                (cosh(rotation.θ) * value - sinh(rotation.θ) * real(phase) * branch_value) / normalization
        end
    end
    return new_patch_vectors
end

# A random generator of 1 to 3 qubits whose qubits are a patch of the sum, connected or not.
function randomgenerator(rng, psum)
    candidates = [S.qubitsof(patch) for patch in psum.cover.patches if 1 <= count_ones(patch) <= 3]
    return shuffle(rng, rand(rng, candidates))
end

function referencecheck(say)
    rng = Xoshiro(13)
    worst = 0.0
    cases = 0
    for ℓ in (2, 3, 4)
        for closure in (nothing, ConditionalClosure(EDGES; depth=0), ConditionalClosure(EDGES; depth=1),
            ConditionalClosure(EDGES; depth=3), ConditionalClosure(EDGES; depth=2, keepadded=false),
            ConditionalClosure(EDGES; depth=3, keepadded=false))
            psum = PatchworkPauliSum(NQ, connectedpatches(EDGES, ℓ))
            # a random state of the sum: exact gates from |0…0⟩ would leave many coefficients at zero
            for patch_vector in psum.blocks
                patch_vector .= 0.6 .* (2 .* rand(rng, length(patch_vector)) .- 1)
            end
            psum.blocks[1][1] = 1

            for trial in 1:6
                # a single gate, or up to three imaginary rotations on disjoint qubits
                rotations = Rotation[]
                for _ in 1:(isodd(trial) ? 1 : 3)
                    group = randomgenerator(rng, psum)
                    if any(rotation -> !isempty(intersect(rotation.qubits, group)), rotations)
                        continue
                    end
                    push!(rotations, randomrotation(rng, group, true))
                end

                expected = deepcopy(psum.blocks)
                for rotation in rotations
                    expected = referenceimaginary(psum, expected, rotation, closure)
                end
                circuit = [gateof(rotation) for rotation in rotations]
                thetas = [rotation.θ for rotation in rotations]
                propagate!(circuit, psum, thetas; heisenberg=false, closure, thread=trial <= 3)
                worst = max(worst, largest(psum.blocks, expected))
                cases += 1
            end
        end
    end
    say("reference: $cases random imaginary rotations, single and in groups, on 1-3 qubits of 3 × 3 (ℓ = 2, 3, 4), " *
        "truncated and closed at depth 0-3 keeping or closing the added qubits: largest difference " *
        @sprintf("%.2e", worst))
    return worst
end

say(line) = (println(line); flush(stdout))
worst = maximum(check(say) for check in (exactcheck, paulisumcheck, referencecheck))
say(@sprintf("largest difference over all checks: %.2e", worst))
if worst >= 1e-12
    error("a check differs by more than 1e-12")
end
