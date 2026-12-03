### threads.jl
##
# The threads of a gate: its patches or supports taken one by one by one task per thread, and the tables they share.
##
###

# Runs f(item, task) for every item of `items`, on one task per thread, numbered from 1, each taking the next item when
# it is done with the last, in the order given.
function foreachitem(f::F, items::AbstractVector{Int}, thread::Bool) where {F}
    ntasks = thread ? min(Threads.nthreads(), length(items)) : 1
    if ntasks <= 1
        foreach(item -> f(item, 1), items)
        return
    end

    next_item = Threads.Atomic{Int}(1)
    PropagationBase._eachtask(ntasks) do task
        while true
            item_number = Threads.atomic_add!(next_item, 1)
            if item_number > length(items)
                break
            end
            f(items[item_number], task)
        end
    end
    return
end

# the lock under which the tables the threads share are made
const TABLE_LOCK = ReentrantLock()

# The entry of `table` at `index`, made by `make()` under the lock the first time it is asked for; the threads of a
# gate read the entries made before without the lock.
function memoized!(make::F, table::AbstractArray, index) where {F}
    entry = table[index]
    if entry === nothing
        lock(TABLE_LOCK) do
            if table[index] === nothing
                table[index] = make()
            end
        end
        entry = table[index]
    end
    return entry
end
