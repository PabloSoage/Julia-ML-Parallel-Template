function crossvalidation(N::Int64, k::Int64)
    @assert k >= 10 && N >= k "Input values are too small"

    repeated = repeat(collect(1:k), ceil(Int64, N / k))
    subsets = repeated[1:N]
    return shuffle!(subsets)
end;

function crossvalidation(targets::AbstractArray{Bool,1}, k::Int64)
    N = length(targets)
    folds = zeros(Int, N)  # Allocate memory for output vector

    # Positives: asign folds
    folds[findall(targets)] = crossvalidation(sum(targets), k)

    # Negatives: asign folds
    folds[findall(.!targets)] = crossvalidation(sum(.!targets), k)

    return folds
end

function crossvalidation(targets::AbstractArray{Bool,2}, k::Int64)
    @assert(all(sum(targets, dims=1) .>= k))

    num_classes = size(targets, 2)
    
    # Special case: binary classification with single column (true/false encoding)
    if num_classes == 1
        # Convert to vector and use the vector version
        return crossvalidation(vec(targets), k)
    end
    
    # Multi-class case (one-hot encoding with multiple columns)
    folds = zeros(Int64, size(targets, 1))
    
    for i in 1:num_classes
        # For each class, assign its samples to folds, preserving distribution
        folds[findall(targets[:, i])] = crossvalidation(sum(targets[:, i]), k)
    end

    return folds
end

function crossvalidation(targets::AbstractArray{<:Any,1}, k::Int64)
    encoded = oneHotEncoding(targets)         # one-hot
    return crossvalidation(encoded, k)        
end