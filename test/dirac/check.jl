# Checks of the Dirac basis of PatchworkPropagation against the definitions, on state vectors and operators of its
# own: (1) a sum holding every product on 4 spinful sites, from a product of a triplet and a random block on
# interleaved sites, through random hops (of neighbours and across sites), interactions and densities, against the state
# vector; (2) single gates on a sum of 2-site clusters of a ring of 4 sites holding random numbers, against the image of
# every product expanded in the products the sum holds; (3) and (4) the same for pairs of up and down hops applied at
# once; (5) the sum in single precision against the one in double precision on clusters of a 4×3 torus, which the
# largest difference leaves out; (6) a sum holding every product on 6 spinless fermions through random hops,
# density-density gates and densities against the state vector; (7) the expectations of Majorana strings read from the
# Dirac basis against the state vector.
#
#     julia --project=. test/dirac/check.jl
using PauliPropagation, MajoranaPropagation, LinearAlgebra, SparseArrays, Printf, Random
using MajoranaPropagation: scalarproduct
include(joinpath(@__DIR__, "..", "..", "src", "PatchworkPropagation.jl"))
using .PatchworkPropagation
import .PatchworkPropagation as S

# the annihilation operator of fermion f of n, f = 2s - 1 up and 2s down on site s, in the Jordan–Wigner order of the
# fermions, on the occupations with fermion f at bit f - 1
function annihilation(n, f)
    operator = spzeros(ComplexF64, 2^n, 2^n)
    for occupation in 0:2^n-1
        if (occupation >> (f - 1)) & 1 == 1
            operator[occupation ⊻ (1 << (f - 1)) + 1, occupation + 1] = (-1)^count_ones(occupation & ((1 << (f - 1)) - 1))
        end
    end
    return operator
end

# a letter none, z = 1 - 2n, c† or c (0 to 3) on the fermion f
function letter(n, f, l)
    c = annihilation(n, f)
    identity = sparse(ComplexF64(1) * I, 2^n, 2^n)
    return (identity, identity - 2c' * c, sparse(c'), c)[l + 1]
end

# the product w↑ w↓ of the words with the letters `up` on the up fermions of `up_sites` and `down` on the down ones
word(n, up_sites, up, down_sites, down) =
    prod([letter(n, 2s - 1, l) for (s, l) in zip(up_sites, up)]; init=sparse(ComplexF64(1) * I, 2^n, 2^n)) *
    prod([letter(n, 2s, l) for (s, l) in zip(down_sites, down)]; init=sparse(ComplexF64(1) * I, 2^n, 2^n))

# every product the sum holds, (support index, entry, up sites, up letters, down sites, down letters), those of the
# canonical up words, which it stores
function products(dsum)
    entries = []
    for (k, (up, down)) in enumerate(dsum.cover.supports)
        up_sites, down_sites = S.qubitsof(up), S.qubitsof(down)
        rows = S.blockrows((up, down))
        for column in 1:S.blockcolumns((up, down)), row in 1:rows
            up_word = S.WORDS.canonical[length(up_sites) + 1][row]
            push!(entries, (k, row + rows * (column - 1), up_sites, S.wordletters(up_word, length(up_sites)),
                down_sites, S.wordletters(column, length(down_sites))))
        end
    end
    return entries
end

# every product on the supports of the sum with its value, (value, up sites, up letters, down sites, down letters), the
# rows of the adjoints of canonical up words read from them as the sum reads them
function allproducts(dsum)
    entries = []
    for (k, (up, down)) in enumerate(dsum.cover.supports)
        up_sites, down_sites = S.qubitsof(up), S.qubitsof(down)
        up_length, down_length = length(up_sites), length(down_sites)
        rows = S.blockrows((up, down))
        for column in 1:S.blockcolumns((up, down)), word in 1:S.wordcount(up_length)
            row = S.WORDS.row[up_length + 1][word]
            if row > 0
                value = dsum.blocks[k][row + rows * (column - 1)]
            else
                value = S.WORDS.adjoint_sign[up_length + 1][word] * S.WORDS.adjoint_sign[down_length + 1][column] *
                        conj(dsum.blocks[k][-row + rows * (S.WORDS.adjoint[down_length + 1][column] - 1)])
            end
            push!(entries, (value, up_sites, S.wordletters(word, up_length), down_sites,
                S.wordletters(column, down_length)))
        end
    end
    return entries
end

# the generator of a gate of MajoranaPropagation on n fermions, of spinful sites or, for :hop, :nn and :n, spinless
function generator(n, gate)
    if gate.symbol == :nupndn
        s = only(gate.sites)
        cu, cd = annihilation(n, 2s - 1), annihilation(n, 2s)
        return (cu' * cu) * (cd' * cd)
    elseif gate.symbol in (:nup, :ndn)
        c = annihilation(n, 2only(gate.sites) - (gate.symbol == :nup ? 1 : 0))
        return c' * c
    elseif gate.symbol == :n
        c = annihilation(n, only(gate.sites))
        return c' * c
    end
    i, j = gate.sites
    offset = gate.symbol == :hopup ? 1 : gate.symbol == :hopdn ? 0 : nothing
    ci, cj = offset === nothing ? (annihilation(n, i), annihilation(n, j)) :
             (annihilation(n, 2i - offset), annihilation(n, 2j - offset))
    if gate.symbol == :nn
        return (ci' * ci) * (cj' * cj)
    end
    return ci' * cj + cj' * ci
end

struct Block
    fermions::Vector{Int}
    terms::Vector{Pair{Int,Float64}}
end

# the state vector of a product of blocks, each its creation operators in increasing order on the vacuum
function statevector(n, blocks)
    ψ = zeros(ComplexF64, 2^n)
    ψ[1] = 1
    for block in blocks
        next = zeros(ComplexF64, 2^n)
        for (occupation, amplitude) in block.terms
            operator = prod([sparse(annihilation(n, f)') for f in 1:n if (occupation >> (f - 1)) & 1 == 1];
                init=sparse(ComplexF64(1) * I, 2^n, 2^n))
            next .+= amplitude .* (operator * ψ)
        end
        ψ = next
    end
    return ψ
end

function randomgate(rng, nsites)
    draw = rand(rng)
    if draw < 0.25
        return FermionicRotation(:nupndn, rand(rng, 1:nsites))
    elseif draw < 0.4
        return FermionicRotation(rand(rng, (:nup, :ndn)), rand(rng, 1:nsites))
    end
    return FermionicRotation(rand(rng, (:hopup, :hopdn)), sort(randperm(rng, nsites)[1:2]))
end

function fullcheck(rng)
    nsites, n = 4, 8
    # a triplet on sites 1 and 3, one up and one down particle in a random state of sites 2 and 4 that conserves both
    # numbers, written as the blocks of initialblocks, their sites interleaved
    triplet = Block([1, 2, 5, 6], [(1 << 0 | 1 << 5) => 1 / sqrt(2), (1 << 1 | 1 << 4) => 1 / sqrt(2)])
    amplitudes = normalize(randn(rng, 4))
    random_block = Block([3, 4, 7, 8], [(1 << 2 | 1 << 3) => amplitudes[1], (1 << 2 | 1 << 7) => amplitudes[2],
        (1 << 6 | 1 << 3) => amplitudes[3], (1 << 6 | 1 << 7) => amplitudes[4]])
    blocks = [triplet, random_block]
    dsum = S.productstate!(PatchworkDiracSum(nsites, [1:nsites]; spinful=true), blocks)
    ψ = statevector(n, blocks)
    entries = products(dsum)
    words = [word(n, us, ul, ds, dl) for (_, _, us, ul, ds, dl) in entries]
    initial = maximum(abs(dsum.blocks[k][e] - dot(ψ, w * ψ)) for ((k, e), w) in zip(entries, words))

    circuit = [randomgate(rng, nsites) for _ in 1:40]
    thetas = 2π .* rand(rng, length(circuit))
    propagate!(circuit, dsum, thetas)
    for (gate, θ) in zip(circuit, thetas)
        ψ = exp(-im * θ * Matrix(generator(n, gate))) * ψ
    end
    final = maximum(abs(dsum.blocks[k][e] - dot(ψ, w * ψ)) for ((k, e), w) in zip(entries, words))
    println(@sprintf("full: every product on 4 sites (%d), from a triplet and a random block on interleaved sites, against the state vector: ", length(entries)) *
            @sprintf("%.2e at the start, %.2e after 40 random hops, interactions and densities", initial, final))
    return max(initial, final)
end

function truncatedcheck(rng)
    nsites, n = 4, 8
    dsum = PatchworkDiracSum(nsites, [(1, 2), (2, 3), (3, 4), (4, 1)], 2; spinful=true)
    # random numbers on the products of a state's form: the row of the word of z alone, its own adjoint, keeps
    # ⟨z w'⟩ = s conj⟨z w⟩ along its columns
    for (block, (up, down)) in zip(dsum.blocks, dsum.cover.supports)
        block .= randn(rng, ComplexF64, length(block))
        rows, down_length = S.blockrows((up, down)), count_ones(down)
        for column in 1:S.blockcolumns((up, down))
            adjoint = S.WORDS.adjoint[down_length + 1][column]
            if adjoint > column
                block[1 + rows * (adjoint - 1)] = S.WORDS.adjoint_sign[down_length + 1][column] * conj(block[1 + rows * (column - 1)])
            elseif adjoint == column
                block[1 + rows * (column - 1)] = real(block[1 + rows * (column - 1)])
            end
        end
    end
    entries = products(dsum)
    words = [word(n, us, ul, ds, dl) for (_, _, us, ul, ds, dl) in entries]
    held = allproducts(dsum)
    held_words = [word(n, us, ul, ds, dl) for (_, us, ul, ds, dl) in held]
    norms = [real(dot(w, w)) for w in held_words]
    worst = 0.0
    gates = [FermionicRotation(:hopup, [1, 2]), FermionicRotation(:hopdn, [2, 3]), FermionicRotation(:hopup, [1, 3]),
        FermionicRotation(:hopdn, [2, 4]), FermionicRotation(:hopup, [1, 4]), FermionicRotation(:nupndn, 2)]
    for gate in gates
        θ = 2π * rand(rng)
        unitary = exp(-im * θ * Matrix(generator(n, gate)))
        stepped = propagate!([gate], copy(dsum), [θ])
        for ((k, e), w) in zip(entries, words)
            image = unitary' * (w * unitary)
            expected = sum(dot(w2, image) / norm2 * value for ((value,), w2, norm2) in zip(held, held_words, norms))
            worst = max(worst, abs(stepped.blocks[k][e] - expected))
        end
    end
    println(@sprintf("truncated: 2-site clusters of a ring of 4 holding random numbers, %d gates (hops of neighbours and ", length(gates)) *
            @sprintf("across a site, an interaction), every product against its image in the products held: %.2e", worst))
    return worst
end

# a random circuit of pairs of an up and a down hop of the same sites and angle, and interactions
function randompaircircuit(rng, nsites, npairs)
    circuit, thetas = FermionicRotation[], Float64[]
    for _ in 1:npairs
        if rand(rng) < 0.3
            push!(circuit, FermionicRotation(:nupndn, rand(rng, 1:nsites)))
            push!(thetas, 2π * rand(rng))
        else
            sites = sort(randperm(rng, nsites)[1:2])
            θ = 2π * rand(rng)
            append!(circuit, [FermionicRotation(:hopup, sites), FermionicRotation(:hopdn, sites)])
            append!(thetas, [θ, θ])
        end
    end
    return circuit, thetas
end

# the expectation of a product in a sum, read from the row of its up word or of that word's adjoint
function heldvalue(dsum, up_sites, up_letters, down_sites, down_letters)
    T = typeof(dsum.cover.supports[1][1])
    index = S.locatesupport(dsum, (S.maskof(T, up_sites), S.maskof(T, down_sites)))
    up_word, down_word = S.wordindex(up_letters), S.wordindex(down_letters)
    up_length, down_length = length(up_sites), length(down_sites)
    rows = S.canonicalcount(up_length)
    row = S.WORDS.row[up_length + 1][up_word]
    if row > 0
        return dsum.blocks[index][row + rows * (down_word - 1)]
    end
    return S.WORDS.adjoint_sign[up_length + 1][up_word] * S.WORDS.adjoint_sign[down_length + 1][down_word] *
           conj(dsum.blocks[index][-row + rows * (S.WORDS.adjoint[down_length + 1][down_word] - 1)])
end

function paircheck(rng)
    nsites, n = 4, 8
    # a triplet on sites 1 and 2, a doublon on site 3 and a hole on site 4
    triplet = Block([1, 2, 3, 4], [(1 << 0 | 1 << 3) => 1 / sqrt(2), (1 << 1 | 1 << 2) => 1 / sqrt(2)])
    doublon = Block([5, 6], [(1 << 4 | 1 << 5) => 1.0])
    hole = Block([7, 8], [0 => 1.0])
    blocks = [triplet, doublon, hole]
    circuit, thetas = randompaircircuit(rng, nsites, 30)
    ψ = statevector(n, blocks)
    for (gate, θ) in zip(circuit, thetas)
        ψ = exp(-im * θ * Matrix(generator(n, gate))) * ψ
    end
    worst = 0.0
    dsum = S.productstate!(PatchworkDiracSum(nsites, [1:nsites]; spinful=true), blocks)
    propagate!(circuit, dsum, thetas; pairgates=true)
    for up in S.eachsubset(UInt64(15)), down in S.eachsubset(UInt64(15))
        up_sites, down_sites = S.qubitsof(up), S.qubitsof(down)
        for up_word in 1:S.wordcount(length(up_sites)), down_word in 1:S.wordcount(length(down_sites))
            ul, dl = S.wordletters(up_word, length(up_sites)), S.wordletters(down_word, length(down_sites))
            worst = max(worst, abs(heldvalue(dsum, up_sites, ul, down_sites, dl) - dot(ψ, word(n, up_sites, ul, down_sites, dl) * ψ)))
        end
    end
    println(@sprintf("pairs: every product on 4 sites from a triplet, a doublon and a hole, through 30 random pairs of up and ") *
            @sprintf("down hops and interactions, against the state vector: %.2e", worst))
    return worst
end

function pairtruncatedcheck(rng)
    nsites, n = 4, 8
    dsum = PatchworkDiracSum(nsites, [(1, 2), (2, 3), (3, 4), (4, 1)], 2; spinful=true)
    for (block, (up, down)) in zip(dsum.blocks, dsum.cover.supports)
        block .= randn(rng, ComplexF64, length(block))
        rows, down_length = S.blockrows((up, down)), count_ones(down)
        for column in 1:S.blockcolumns((up, down))
            adjoint = S.WORDS.adjoint[down_length + 1][column]
            if adjoint > column
                block[1 + rows * (adjoint - 1)] = S.WORDS.adjoint_sign[down_length + 1][column] * conj(block[1 + rows * (column - 1)])
            elseif adjoint == column
                block[1 + rows * (column - 1)] = real(block[1 + rows * (column - 1)])
            end
        end
    end
    entries = products(dsum)
    held = allproducts(dsum)
    held_words = [word(n, us, ul, ds, dl) for (_, us, ul, ds, dl) in held]
    norms = [real(dot(w, w)) for w in held_words]
    worst = 0.0
    for sites in ([1, 2], [1, 3], [2, 4])
        θ = 2π * rand(rng)
        gates = [FermionicRotation(:hopup, sites), FermionicRotation(:hopdn, sites)]
        unitary = exp(-im * θ * Matrix(generator(n, gates[1]) + generator(n, gates[2])))
        stepped = propagate!(gates, copy(dsum), [θ, θ]; pairgates=true)
        for (k, e, us, ul, ds, dl) in entries
            image = unitary' * (word(n, us, ul, ds, dl) * unitary)
            expected = sum(dot(w2, image) / norm2 * value for ((value,), w2, norm2) in zip(held, held_words, norms))
            worst = max(worst, abs(stepped.blocks[k][e] - expected))
        end
    end
    println(@sprintf("pairs truncated: 2-site clusters of a ring of 4 holding random numbers, 3 pairs of up and down hops ") *
            @sprintf("(neighbours and across a site), every product against its image in the products held: %.2e", worst))
    return worst
end

function precisioncheck()
    # the triplet state of the 4×3 torus of the paper's setup, written out: sites 1..12 in rows of 4, triplets on
    # (2, 3), (4, 5), (6, 7), (9, 10), (11, 12), a hole on 1 and a doublon on 8
    nsites = 12
    bonds = [[(4r + c, 4r + mod(c, 4) + 1) for r in 0:2 for c in 1:4]; [(4r + c, 4mod(r + 1, 3) + c) for r in 0:2 for c in 1:4]]
    bonds = [(min(b...), max(b...)) for b in bonds]
    blocks = [Block([1, 2], [0 => 1.0]), Block([15, 16], [(1 << 14 | 1 << 15) => 1.0])]
    for (s, s2) in ((2, 3), (4, 5), (6, 7), (9, 10), (11, 12))
        f = [2s - 1, 2s, 2s2 - 1, 2s2]
        push!(blocks, Block(f, [(1 << (f[1] - 1) | 1 << (f[4] - 1)) => 1 / sqrt(2), (1 << (f[2] - 1) | 1 << (f[3] - 1)) => 1 / sqrt(2)]))
    end
    circuit, thetas = FermionicRotation[], Float64[]
    for _ in 1:3
        for (i, j) in bonds
            append!(circuit, [FermionicRotation(:hopup, [i, j]), FermionicRotation(:hopdn, [i, j])])
            append!(thetas, [0.07, 0.07])
        end
        for s in 1:nsites
            push!(circuit, FermionicRotation(:nupndn, s))
            push!(thetas, 0.4)
        end
    end
    sums = [S.productstate!(PatchworkDiracSum(precision, nsites, bonds, 3; spinful=true), blocks)
            for precision in (Float64, Float32)]
    for dsum in sums
        propagate!(circuit, dsum, thetas; pairgates=true)
    end
    double, single = sums
    worst = maximum(maximum(abs.(low .- high)) for (low, high) in zip(single.blocks, double.blocks))
    println(@sprintf("precision: 3-site clusters of a 4×3 torus, triplets, 3 steps of pairs of hops and interactions: ") *
            @sprintf("the sum in single precision against the one in double precision %.2e", worst))
    return worst
end

# the product of the letters `letters` on the spinless fermions `sites`
spinlessword(n, sites, letters) =
    prod([letter(n, s, l) for (s, l) in zip(sites, letters)]; init=sparse(ComplexF64(1) * I, 2^n, 2^n))

function spinlesscheck(rng)
    n = 6
    # two particles on the fermions 1, 3, 5 and two on 2, 4, 6, each in a random state
    blocks = Block[]
    for fermions in ([1, 3, 5], [2, 4, 6])
        occupations = [reduce(|, 1 .<< (pair .- 1)) for pair in ([fermions[1], fermions[2]], [fermions[1], fermions[3]], [fermions[2], fermions[3]])]
        amplitudes = normalize(randn(rng, 3))
        push!(blocks, Block(fermions, [occupation => amplitude for (occupation, amplitude) in zip(occupations, amplitudes)]))
    end
    dsum = S.productstate!(PatchworkDiracSum(n, [1:n]), blocks)
    ψ = statevector(n, blocks)
    entries = products(dsum)
    words = [spinlessword(n, us, ul) for (_, _, us, ul, _, _) in entries]
    initial = maximum(abs(dsum.blocks[k][e] - dot(ψ, w * ψ)) for ((k, e), w) in zip(entries, words))

    circuit = FermionicRotation[]
    for _ in 1:40
        draw = rand(rng)
        if draw < 0.25
            push!(circuit, FermionicRotation(:n, rand(rng, 1:n)))
        elseif draw < 0.5
            push!(circuit, FermionicRotation(:nn, sort(randperm(rng, n)[1:2])))
        else
            push!(circuit, FermionicRotation(:hop, sort(randperm(rng, n)[1:2])))
        end
    end
    thetas = 2π .* rand(rng, length(circuit))
    propagate!(circuit, dsum, thetas)
    for (gate, θ) in zip(circuit, thetas)
        ψ = exp(-im * θ * Matrix(generator(n, gate))) * ψ
    end
    final = maximum(abs(dsum.blocks[k][e] - dot(ψ, w * ψ)) for ((k, e), w) in zip(entries, words))
    println(@sprintf("spinless: every product on 6 fermions (%d), from two random blocks on interleaved fermions, against the state vector: ", length(entries)) *
            @sprintf("%.2e at the start, %.2e after 40 random hops, density-density gates and densities", initial, final))
    return max(initial, final)
end

# a Majorana string of MajoranaPropagation on n fermions as a matrix on the occupations: i^(⌊w/2⌋ mod 2) times the
# product of its modes γ_f = c_f + c_f† and γ'_f = i (c_f† - c_f) in increasing order
function majoranamatrix(n, term)
    matrix = sparse(ComplexF64(im^((count_ones(term) >> 1) & 1)) * I, 2^n, 2^n)
    for f in 1:n
        c = annihilation(n, f)
        if (term >> (2f - 2)) & 1 == 1
            matrix = matrix * (c + c')
        end
        if (term >> (2f - 1)) & 1 == 1
            matrix = matrix * (im * (c' - c))
        end
    end
    return matrix
end

function readoutcheck(rng)
    nsites, n = 4, 8
    # a triplet and a random block on interleaved sites through random gates, and a triplet, a doublon and a hole
    # through pairs of hops and interactions applied in pairs
    triplet = Block([1, 2, 5, 6], [(1 << 0 | 1 << 5) => 1 / sqrt(2), (1 << 1 | 1 << 4) => 1 / sqrt(2)])
    amplitudes = normalize(randn(rng, 4))
    random_block = Block([3, 4, 7, 8], [(1 << 2 | 1 << 3) => amplitudes[1], (1 << 2 | 1 << 7) => amplitudes[2],
        (1 << 6 | 1 << 3) => amplitudes[3], (1 << 6 | 1 << 7) => amplitudes[4]])
    simple = [Block([1, 2, 3, 4], [(1 << 0 | 1 << 3) => 1 / sqrt(2), (1 << 1 | 1 << 2) => 1 / sqrt(2)]),
        Block([5, 6], [(1 << 4 | 1 << 5) => 1.0]), Block([7, 8], [0 => 1.0])]
    worst = 0.0
    for pairgates in (false, true)
        if pairgates
            blocks = simple
            circuit, thetas = randompaircircuit(rng, nsites, 12)
        else
            blocks = [triplet, random_block]
            circuit = [randomgate(rng, nsites) for _ in 1:20]
            thetas = 2π .* rand(rng, length(circuit))
        end
        ψ = statevector(n, blocks)
        for (gate, θ) in zip(circuit, thetas)
            ψ = exp(-im * θ * Matrix(generator(n, gate))) * ψ
        end
        dsum = S.productstate!(PatchworkDiracSum(nsites, [1:nsites]; spinful=true), blocks)
        propagate!(circuit, dsum, thetas; pairgates)
        for term in 0:4^n-1
            worst = max(worst, abs(getcoeff(dsum, MajoranaString(n, term)) - real(dot(ψ, majoranamatrix(n, term) * ψ))))
        end
        operator = MajoranaSum(nsites, :nupndn, 2) + MajoranaSum(nsites, :hopup, [1, 3]) + MajoranaSum(nsites, :hopdn, [2, 4])
        expected = sum(coeff * real(dot(ψ, majoranamatrix(n, term) * ψ)) for (term, coeff) in operator)
        worst = max(worst, abs(scalarproduct(dsum, operator) - expected))
    end
    println(@sprintf("readout: every Majorana string on 4 spinful sites (%d), from the Dirac basis after random gates, one by one and in pairs, ", 4^n) *
            @sprintf("and a MajoranaSum through scalarproduct, against the state vector: %.2e", worst))
    return worst
end

# A closure that knows the exact state: a string outside the sum is the identity times its expectation in the state
# vector the closure holds, which the check keeps at the state before every gate; `wordof` gives a string's matrix.
struct OracleClosure{F}
    ψ::Vector{ComplexF64}
    wordof::F
end

function (closure::OracleClosure)(term, outside, dsum)
    up_sites, up_letters, down_sites, down_letters = S.termwords(dsum, term)
    return [(zero(term), dot(closure.ψ, closure.wordof(up_sites, up_letters, down_sites, down_letters) * closure.ψ))]
end

function ownclosurecheck(rng)
    # spinful: the 2-site clusters of a ring of 4 sites from a triplet, a doublon and a hole, through hops of neighbours
    # and across, interactions and densities, single and in pairs, which take strings outside the clusters
    nsites, n = 4, 8
    blocks = [Block([1, 2, 3, 4], [(1 << 0 | 1 << 3) => 1 / sqrt(2), (1 << 1 | 1 << 2) => 1 / sqrt(2)]),
        Block([5, 6], [(1 << 4 | 1 << 5) => 1.0]), Block([7, 8], [0 => 1.0])]
    worst = 0.0
    for pairgates in (false, true)
        dsum = S.productstate!(PatchworkDiracSum(nsites, [(1, 2), (2, 3), (3, 4), (4, 1)], 2; spinful=true), blocks)
        oracle = OracleClosure(statevector(n, blocks), (us, ul, ds, dl) -> word(n, us, ul, ds, dl))
        circuit, thetas = randompaircircuit(rng, nsites, 20)
        if !pairgates
            push!(circuit, FermionicRotation(:nup, 2), FermionicRotation(:hopdn, [1, 3]))
            push!(thetas, 2π * rand(rng), 2π * rand(rng))
        end
        k = 1
        while k <= length(circuit)
            paired = pairgates && circuit[k].symbol == :hopup
            gates = paired ? circuit[k:k+1] : circuit[k:k]
            angles = thetas[k:k+length(gates)-1]
            propagate!(gates, dsum, angles; pairgates=paired, closure=oracle)
            oracle.ψ .= exp(-im * Matrix(sum(θ * generator(n, gate) for (gate, θ) in zip(gates, angles)))) * oracle.ψ
            k += length(gates)
        end
        for (k, e, us, ul, ds, dl) in products(dsum)
            worst = max(worst, abs(dsum.blocks[k][e] - dot(oracle.ψ, word(n, us, ul, ds, dl) * oracle.ψ)))
        end
    end

    # spinless: the 2-site clusters of a ring of 6 fermions through hops and density-density gates of any two
    n = 6
    spinless = [Block([1, 3, 5], [(1 << 0 | 1 << 2) => 0.6, (1 << 2 | 1 << 4) => 0.8]),
        Block([2, 4, 6], [(1 << 3) => 1.0])]
    dsum = S.productstate!(PatchworkDiracSum(n, [(f, mod1(f + 1, n)) for f in 1:n], 2), spinless)
    oracle = OracleClosure(statevector(n, spinless), (us, ul, _, _) -> spinlessword(n, us, ul))
    for _ in 1:30
        gate = FermionicRotation(rand(rng) < 0.6 ? :hop : :nn, sort(randperm(rng, n)[1:2]))
        θ = 2π * rand(rng)
        propagate!([gate], dsum, [θ]; closure=oracle)
        oracle.ψ .= exp(-im * θ * Matrix(generator(n, gate))) * oracle.ψ
    end
    for (k, e, us, ul, _, _) in products(dsum)
        worst = max(worst, abs(dsum.blocks[k][e] - dot(oracle.ψ, spinlessword(n, us, ul) * oracle.ψ)))
    end

    println("closures of one's own: one knowing the exact state keeps the 2-site clusters of a ring of 4 spinful " *
            @sprintf("sites (single gates and pairs) and of 6 spinless fermions exact: %.2e", worst))
    return worst
end

rng = Xoshiro(7)
worst = max(fullcheck(rng), truncatedcheck(rng), paircheck(rng), pairtruncatedcheck(rng))
precisioncheck()
worst = max(worst, spinlesscheck(rng), readoutcheck(rng), ownclosurecheck(rng))
println(@sprintf("largest difference over all checks: %.2e", worst))
