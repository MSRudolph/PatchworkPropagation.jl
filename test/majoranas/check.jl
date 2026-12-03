# Checks of the Majorana basis of PatchworkPropagation: (1) the products and phases of the strings against
# MajoranaPropagation, and the Fock states; (2) a sum holding every string against the exact state vector, through
# random circuits of Majorana and fermionic rotations, frozen or not, in the Schrödinger picture, real and imaginary;
# (3) a sum holding every string against MajoranaPropagation's own propagation of a MajoranaSum in the Heisenberg
# picture; (4) the truncation of random rotations, on small patches of a state, against a reference that evaluates
# every string from the definitions; (5) the two pictures give the same ⟨O⟩; (6) the sum as a Majorana sum of
# MajoranaPropagation, against a MajoranaSum holding the same strings; (7) every symbol of MajoranaPropagation that
# makes a rotation, for spinless and for spinful sites, in both pictures against MajoranaPropagation's own propagation.
#
#     julia --project=. test/majoranas/check.jl
using PauliPropagation, MajoranaPropagation, LinearAlgebra, Printf, Random
using MajoranaPropagation: ImaginaryMajoranaRotation, ImaginaryFermionicRotation, scalarproduct, overlapwithfock
include(joinpath(@__DIR__, "..", "..", "src", "PatchworkPropagation.jl"))
using .PatchworkPropagation
import .PatchworkPropagation as S
include(joinpath(@__DIR__, "reference.jl"))

### Random circuits

# A random even string on one to three fermions of `nfermions`, near one another or not.
function randomgenerator(rng, nfermions)
    TT = S.getinttype(nfermions)
    while true
        fermions = shuffle(rng, 1:nfermions)[1:rand(rng, 1:3)]
        term = zero(TT)
        for fermion in fermions
            term = S.setpauli(term, rand(rng, 1:3), fermion)
        end
        if iseven(count_ones(term))
            return term
        end
    end
end

# A random circuit of Majorana rotations about random strings and of fermionic rotations of MajoranaPropagation on
# random pairs of fermions, with its parameters.
function randomcircuit(rng, nfermions, ngates; imaginary=false)
    circuit = []
    thetas = Float64[]
    for _ in 1:ngates
        draw = rand(rng)
        if draw < 0.5
            generator = randomgenerator(rng, nfermions)
            push!(circuit, imaginary ? ImaginaryMajoranaRotation(generator) : MajoranaRotation(generator))
        else
            pair = sort(shuffle(rng, 1:nfermions)[1:2])
            symbol = rand(rng, (:hop, :nn, :n))
            sites = symbol == :n ? pair[1] : pair
            push!(circuit, imaginary ? ImaginaryFermionicRotation(symbol, sites) : FermionicRotation(symbol, sites))
        end
        push!(thetas, imaginary ? 0.5 * rand(rng) : 2π * rand(rng))
    end
    return circuit, thetas
end

# the circuit with every other gate frozen at its parameter, and the parameters of the others
function freezeevery(circuit, thetas)
    frozen = Any[]
    for (k, (gate, θ)) in enumerate(zip(circuit, thetas))
        push!(frozen, iseven(k) ? PauliPropagation.freeze(gate, θ) : gate)
    end
    return frozen, thetas[1:2:end]
end

# ψ through the circuit in the Schrödinger picture
function exactstate(nfermions, occupied, circuit, thetas; imaginary=false)
    ψ = fockvector(nfermions, occupied)
    for (gate, θ) in zip(circuit, thetas), (term, angle) in referencerotations(gate, θ, nfermions)
        rotate!(ψ, term, angle; imaginary)
    end
    return ψ
end

largestdifference(left, right) = maximum(maximum(abs.(a .- b); init=0.0) for (a, b) in zip(left, right))

### (1) Products, phases and Fock states

function algebracheck(say)
    rng = Xoshiro(1)
    nfermions = 6
    TT = S.getinttype(nfermions)

    worst = 0.0
    for _ in 1:2000
        left, right = TT(rand(rng, 0:4^nfermions-1)), TT(rand(rng, 0:4^nfermions-1))
        phase, term = product(left, right, nfermions)
        ours = S.conventionsign(left) * S.conventionsign(right) * S.conventionsign(term) *
               im^S.productexponent(left, right)
        worst = max(worst, abs(phase - ours))
    end

    occupied = [1, 3, 4]
    fock = FockState(nfermions, occupied)
    msum = fockstate!(PatchworkMajoranaSum(nfermions, [1:nfermions]), fock)
    ψ = fockvector(nfermions, occupied)
    for patch_strings in allstrings(msum), term in patch_strings
        worst = max(worst, abs(getcoeff(msum, term) - expectation(ψ, term)))
    end

    say("algebra: products of random strings on $nfermions fermions against MajoranaPropagation, and the strings of " *
        "a Fock state against its state vector: largest difference " * @sprintf("%.2e", worst))
    return worst
end

### (2) The exact state

function exactcheck(say)
    rng = Xoshiro(7)
    nfermions = 6
    occupied = [2, 3, 5]
    worst = 0.0
    for imaginary in (false, true), _ in 1:3
        circuit, thetas = randomcircuit(rng, nfermions, 24; imaginary)
        msum = fockstate!(PatchworkMajoranaSum(nfermions, [1:nfermions]), FockState(nfermions, occupied))
        frozen_circuit, free_thetas = freezeevery(circuit, thetas)
        propagate!(frozen_circuit, msum, free_thetas; heisenberg=false)

        ψ = exactstate(nfermions, occupied, circuit, thetas; imaginary)
        for patch_strings in allstrings(msum), term in patch_strings
            worst = max(worst, abs(getcoeff(msum, term) - expectation(ψ, term)))
        end
    end
    say("exact: $nfermions fermions, all $(4^nfermions) strings held, 3 random circuits of 24 real and of 24 " *
        "imaginary rotations, every other one frozen, from a Fock state in the Schrödinger picture, against the " *
        "state vector: largest difference " * @sprintf("%.2e", worst))
    return worst
end

### (3) MajoranaPropagation

function majoranasumcheck(say)
    rng = Xoshiro(5)
    nfermions = 5
    TT = S.getinttype(nfermions)
    fock = FockState(nfermions, [1, 4])
    worst = 0.0
    for _ in 1:3
        circuit, thetas = randomcircuit(rng, nfermions, 16)
        operator = MajoranaSum(Float64, nfermions)
        for term in 0:4^nfermions-1
            if iseven(count_ones(term))
                add!(operator, TT(term), randn(rng))
            end
        end
        msum = add!(PatchworkMajoranaSum(nfermions, [1:nfermions]), operator)

        expected = propagate!(circuit, deepcopy(operator), thetas; min_abs_coeff=0)
        propagate!(circuit, msum, thetas; heisenberg=true)
        for (term, coeff) in expected
            worst = max(worst, abs(getcoeff(msum, term) - coeff))
        end
        worst = max(worst, abs(overlapwithfock(msum, fock) - overlapwithfock(expected, fock)))
    end
    say("MajoranaSum: $nfermions fermions, all even strings held, a random even operator through 3 random circuits " *
        "in the Heisenberg picture, against propagate of MajoranaPropagation: largest difference " *
        @sprintf("%.2e", worst))
    return worst
end

### (4) The reference

# A ring of eight fermions with one chord, and a state on it: a Fock state through a random circuit.
const RING = [[(fermion, mod1(fermion + 1, 8)) for fermion in 1:8]; [(2, 6)]]

function ringstate(rng, msum)
    circuit, thetas = randomcircuit(rng, 8, 12)
    return statefrom(msum, exactstate(8, [1, 2, 5, 7], circuit, thetas))
end

function referencecheck(say)
    rng = Xoshiro(11)
    worst = 0.0
    cases = 0
    for ℓ in (2, 3, 4), _ in 1:4
        msum = ringstate(rng, PatchworkMajoranaSum(8, RING, ℓ))
        generator = randomgenerator(rng, 8)
        θ = 2π * rand(rng)
        expected = referencestep(msum, generator, θ)
        stepped = propagate!([MajoranaRotation(generator)], copy(msum), [θ]; heisenberg=false)
        worst = max(worst, largestdifference(stepped.blocks, expected.blocks))
        cases += 1
    end
    say("reference: $cases random rotations on 1-3 fermions of a ring of 8 (ℓ = 2, 3, 4), truncated, against the " *
        "strings one by one: largest difference " * @sprintf("%.2e", worst))
    return worst
end

### (5) The pictures

function picturecheck(say)
    rng = Xoshiro(3)
    circuit, thetas = randomcircuit(rng, 8, 30)
    occupied = [1, 3, 6, 8]
    start() = fockstate!(PatchworkMajoranaSum(8, RING, 3), FockState(8, occupied))
    observable = PatchworkMajoranaSum(8, RING, 3)
    for patch_strings in allstrings(observable), term in patch_strings[2:end]
        set!(observable, term, randn(rng))
    end

    forward = scalarproduct(propagate!(circuit, start(), thetas; heisenberg=false), observable)
    backward = scalarproduct(propagate!(circuit, copy(observable), thetas; heisenberg=true), start())
    on_fock = overlapwithfock(propagate!(circuit, copy(observable), thetas; heisenberg=true), FockState(8, occupied))
    pictures = max(abs(forward - backward), abs(forward - on_fock))

    say("pictures, a ring of 8 fermions, ℓ=3, 30 random rotations: ⟨O⟩ of a random O truncated, Schrödinger against " *
        @sprintf("Heisenberg, by scalarproduct and by overlapwithfock: %.2e", pictures))
    return pictures
end

### (6) The sum as a Majorana sum

# The functions of MajoranaPropagation on Majorana sums, on a sum of patches and on a MajoranaSum holding the same
# strings with the same coefficients, which the sum gives and takes in the phase of MajoranaPropagation.
function interfacecheck(say)
    rng = Xoshiro(9)
    nfermions = 6
    TT = S.getinttype(nfermions)
    chain = [(fermion, fermion + 1) for fermion in 1:nfermions-1]
    msum = PatchworkMajoranaSum(nfermions, chain, 4)
    reference = MajoranaSum(Float64, nfermions)
    for patch_strings in allstrings(msum), term in patch_strings
        coeff = randn(rng)
        set!(msum, term, coeff)
        add!(reference, TT(term), coeff)
    end

    # the largest difference between the pairs of the sum and the coefficients of the MajoranaSum
    function difference(patchwork_sum, majorana_sum)
        worst = abs(length(patchwork_sum) - length(majorana_sum))
        for (term, coeff) in patchwork_sum
            worst = max(worst, abs(coeff - getcoeff(majorana_sum, term)))
        end
        for (term, coeff) in zip(S.terms(patchwork_sum), coefficients(patchwork_sum))
            worst = max(worst, abs(coeff - getcoeff(majorana_sum, term)))
        end
        return worst
    end

    worst = difference(msum, reference)
    worst = max(worst, abs(LinearAlgebra.norm(msum) - LinearAlgebra.norm(reference)))

    shifted, shifted_reference = copy(msum), deepcopy(reference)
    mapcoeffs!(coeff -> 2coeff + 1, shifted)
    mapcoeffs!(coeff -> 2coeff + 1, shifted_reference)
    worst = max(worst, difference(shifted, shifted_reference))

    # the coefficients below zero set to zero in the sum and removed from the MajoranaSum, whose missing strings read 0
    filtered, filtered_reference = copy(msum), deepcopy(reference)
    filter!((term, coeff) -> coeff > 0, filtered)
    filter!((term, coeff) -> coeff > 0, filtered_reference)
    worst = max(worst, maximum(abs(coeff - getcoeff(filtered_reference, term)) for (term, coeff) in filtered))

    total = mapreduce((term, coeff) -> count_ones(term) * coeff, +, msum; init=0.0)
    expected = sum(count_ones(term) * coeff for (term, coeff) in reference)
    worst = max(worst, abs(total - expected))

    operator = MajoranaSum(Float64, nfermions)
    for term in rand(rng, [string for patch_strings in allstrings(msum) for string in patch_strings], 20)
        add!(operator, TT(term), randn(rng))
    end
    worst = max(worst, abs(scalarproduct(msum, operator) - scalarproduct(reference, operator)))

    say("interface: a sum on the connected sets of at most 4 of $nfermions fermions holding random numbers against a " *
        "MajoranaSum with the same strings, through iteration, norm, mapcoeffs!, filter!, mapreduce and " *
        "scalarproduct: largest difference " * @sprintf("%.2e", worst))
    return worst
end

### (7) The symbols of MajoranaPropagation

# The symbols of MajoranaPropagation that make a rotation, each with the number of sites it acts on, for spinless and
# for spinful sites; its other symbols are single creation and annihilation operators, strings of odd weight.
const SPINLESS_SYMBOLS = (:n => 1, :hop => 2, :nn => 2, :pair => 2)
const SPINFUL_SYMBOLS = (:nup => 1, :ndn => 1, :hopup => 2, :hopdn => 2, :hop_on_site => 1, :hopupdn => 2, :hole => 1,
    :nupndn => 1, :pairup => 2, :pairdn => 2, :Sz => 1)

function symbolcheck(say)
    rng = Xoshiro(2)
    worst = 0.0
    for (spinful, symbols) in ((false, SPINLESS_SYMBOLS), (true, SPINFUL_SYMBOLS)), (symbol, gate_sites) in symbols
        nsites = spinful ? 3 : 5
        nfermions = spinful ? 2nsites : nsites
        TT = S.getinttype(nfermions)
        gate = FermionicRotation(symbol, gate_sites == 1 ? [2] : [1, 3])
        θ = 2π * rand(rng)

        operator = spinful ? MajoranaSum(Float64, nsites, true) : MajoranaSum(Float64, nfermions)
        for term in 0:4^nfermions-1
            if iseven(count_ones(term))
                add!(operator, TT(term), randn(rng))
            end
        end
        expected = propagate!([gate], deepcopy(operator), [θ]; min_abs_coeff=0)

        held = add!(PatchworkMajoranaSum(nsites, [1:nsites]; spinful), operator)
        propagate!([gate], held, [θ]; heisenberg=true)
        for (term, coeff) in expected
            worst = max(worst, abs(getcoeff(held, term) - coeff))
        end

        fock = spinful ? FockState(nsites, [1, 3], [2]) : FockState(nsites, [1, 4])
        state = fockstate!(PatchworkMajoranaSum(nsites, [1:nsites]; spinful), fock)
        propagate!([gate], state, [θ]; heisenberg=false)
        worst = max(worst, abs(scalarproduct(state, operator) - overlapwithfock(expected, fock)))
    end
    say("symbols: the $(length(SPINLESS_SYMBOLS)) spinless and $(length(SPINFUL_SYMBOLS)) spinful symbols of " *
        "MajoranaPropagation that make a rotation, on sums holding every string, in both pictures, against " *
        "propagate of MajoranaPropagation: largest difference " * @sprintf("%.2e", worst))
    return worst
end

### (8) Closures of one's own

# A closure that knows the exact state: a string outside the sum is the identity times its expectation in the state
# vector the closure holds, which the check keeps at the state before every gate.
struct OracleClosure
    ψ::Vector{ComplexF64}
end

(closure::OracleClosure)(term, outside, msum) = [(zero(term), expectation(closure.ψ, term))]

# A closure with fixed estimates: a string outside the sum is half the string without its letters on the gate's
# fermions beyond the patch, if that is even.
function halfclosure(term, outside, msum)
    kept = foldl((string, fermion) -> S.setpauli(string, 0, fermion), outside; init=term)
    return isodd(count_ones(kept)) ? Tuple{typeof(term),Float64}[] : [(kept, 0.5)]
end

function ownclosurecheck(say)
    rng = Xoshiro(13)
    occupied = [1, 3, 6, 8]
    small() = PatchworkMajoranaSum(8, RING, 2)

    # the connected sets of at most 2 fermions, whose strings rotations on fermions anywhere take outside, gate by gate
    exact = 0.0
    for _ in 1:3
        circuit, thetas = randomcircuit(rng, 8, 30)
        msum = fockstate!(small(), FockState(8, occupied))
        oracle = OracleClosure(fockvector(8, occupied))
        for (gate, θ) in zip(circuit, thetas)
            propagate!([gate], msum, [θ]; heisenberg=false, closure=oracle)
            for (term, angle) in referencerotations(gate, θ, 8)
                rotate!(oracle.ψ, term, angle)
            end
        end
        for patch_strings in allstrings(msum), term in patch_strings
            exact = max(exact, abs(getcoeff(msum, term) - expectation(oracle.ψ, term)))
        end
    end

    # ⟨O⟩ of a random operator: in the state propagated forwards against the operator propagated backwards in the
    # Fock state
    pictures = 0.0
    for _ in 1:3
        circuit, thetas = randomcircuit(rng, 8, 30)
        observable = small()
        for patch_strings in allstrings(observable), term in patch_strings
            set!(observable, term, randn(rng))
        end
        start() = fockstate!(small(), FockState(8, occupied))
        state = propagate!(circuit, start(), thetas; heisenberg=false, closure=halfclosure)
        backward = propagate!(circuit, copy(observable), thetas; heisenberg=true, closure=halfclosure)
        pictures = max(pictures, abs(scalarproduct(observable, state) - scalarproduct(backward, start())))
    end

    say("closures of one's own, a ring of 8 fermions, ℓ=2, 3 random circuits of 30 rotations each: one knowing the " *
        @sprintf("exact state against the state vector %.2e; one of fixed estimates, ⟨O⟩ from both pictures %.2e",
            exact, pictures))
    return max(exact, pictures)
end

say(line) = (println(line); flush(stdout))
worst = maximum(check(say) for check in (algebracheck, exactcheck, majoranasumcheck, referencecheck, picturecheck,
    interfacecheck, symbolcheck, ownclosurecheck))
say(@sprintf("largest difference over all checks: %.2e", worst))
if worst >= 1e-12
    error("a check differs by more than 1e-12")
end
