# One-hot encoding
function oneHotEncoding(feature::AbstractArray{<:Any,1}, classes::AbstractArray{<:Any,1})
    # Input validation
    @assert all(∈(classes), feature) "Some values are not present in classes"
    numclasses = length(classes)
    @assert numclasses > 1 "There must be at least two classes"
    
    if (numclasses==2)
        # Binary case: create single column for first class
        return BitArray(reshape(feature .== classes[1], :, 1))
    else
        # Multi-class case: create one column per class
        # hcat concatenates vectors horizontally
        # You compare the feature vector with each element "c" of classes, and concatenate the resulting vectors
        return BitArray(hcat((feature .== c for c in classes)...))
    end
end

oneHotEncoding(feature::AbstractArray{<:Any,1}) = oneHotEncoding(feature, unique(feature));
oneHotEncoding(feature::AbstractArray{Bool,1}) = reshape(feature, :, 1);

# Normalization functions
function calculateMinMaxNormalizationParameters(dataset::AbstractArray{<:Real,2})
    minim = minimum(dataset,dims=1)
    maxim = maximum(dataset,dims=1)
    return minim,maxim
end
function calculateZeroMeanNormalizationParameters(dataset::AbstractArray{<:Real,2})
    med = mean(dataset,dims=1)
    sdesv = std(dataset,dims=1)
    return med,sdesv
end

# Min-max normalization
function normalizeMinMax(dataset::AbstractArray{<:Real,2},normalizationParameters::NTuple{2,AbstractArray{<:Real,2}})
    minim,maxim = normalizationParameters

    result = similar(dataset,Float32,size(dataset))

    result[:,findall(minim .== maxim)].=0
    result .= (dataset .- minim) ./ (maxim.-minim)

    return result
end
normalizeMinMax(dataset::AbstractArray{<:Real,2})=normalizeMinMax(dataset,calculateMinMaxNormalizationParameters(dataset));

function normalizeMinMax!(dataset::AbstractArray{<:Real,2},normalizationParameters::NTuple{2,AbstractArray{<:Real,2}})
    minim,maxim = normalizationParameters

    dataset[:,findall(minim .== maxim)].=0
    dataset .= (dataset .- minim) ./ (maxim.-minim)
end
normalizeMinMax!(dataset::AbstractArray{<:Real,2})=normalizeMinMax!(dataset,calculateMinMaxNormalizationParameters(dataset));

# Zero-mean normalization
function normalizeZeroMean(dataset::AbstractArray{<:Real,2},normalizationParameters::NTuple{2,AbstractArray{<:Real,2}})
    med,sdesv = normalizationParameters

    result = similar(dataset,Float32,size(dataset))

    result[:,findall(sdesv .== 0)].=0
    result .= (dataset .- med) ./ sdesv

    return result
end
normalizeZeroMean(dataset::AbstractArray{<:Real,2})=normalizeZeroMean(dataset,calculateZeroMeanNormalizationParameters(dataset));

function normalizeZeroMean!(dataset::AbstractArray{<:Real,2},normalizationParameters::NTuple{2,AbstractArray{<:Real,2}})
    med,sdesv = normalizationParameters

    dataset[:,findall(sdesv .== 0)].=0
    dataset .= (dataset .- med) ./ sdesv
end
normalizeZeroMean!(dataset::AbstractArray{<:Real,2})=normalizeZeroMean!(dataset,calculateZeroMeanNormalizationParameters(dataset));

# Classification of outputs
function classifyOutputs(outputs::AbstractArray{<:Real,1};threshold::Real=0.5)
    return outputs .>= threshold
end
function classifyOutputs(outputs::AbstractArray{<:Real,2};threshold::Real=0.5)
    if(size(outputs,2)==1)
        return classifyOutputs(outputs[:],threshold=threshold)
    else
        (_,indicesMaxEachInstance) = findmax(outputs, dims=2)
        outputs = falses(size(outputs))
        outputs[indicesMaxEachInstance] .= true
        return outputs
    end
end

# Accuracy calculation
function accuracy(outputs::AbstractArray{Bool,1},targets::AbstractArray{Bool,1})
    return mean(targets .== outputs)
end
function accuracy(outputs::AbstractArray{Bool,2},targets::AbstractArray{Bool,2})
    @assert size(outputs) == size(targets) "Size mismatch: outputs $(size(outputs)) vs targets $(size(targets))"
    if (size(targets,1)==1)
        return accuracy(outputs[:], targets[:])
    else
        return mean(all(targets .== outputs,dims=2))
    end
end
function accuracy(outputs::AbstractArray{<:Real,1},targets::AbstractArray{Bool,1};threshold::Real=0.5)
    return accuracy(classifyOutputs(outputs,threshold=threshold),targets)
end
function accuracy(outputs::AbstractArray{<:Real,2},targets::AbstractArray{Bool,2};threshold::Real=0.5)
    @assert size(outputs) == size(targets) "Size mismatch: outputs $(size(outputs)) vs targets $(size(targets))"
    if(size(targets,1)==1)
        return accuracy(outputs[:],targets[:],threshold=threshold)
    else
        return accuracy(classifyOutputs(outputs,threshold=threshold),targets)
    end
end

# Hold-out
function holdOut(N::Int, P::Real)
    if !(0<P<1)
        throw(ArgumentError("P must be between 0 and 1"))
    end

    aux = randperm(N)[1:round(Int,N*P)]
    training, test = setdiff(1:N,aux), aux
    return training,test
end

function holdOut(data::AbstractArray{<:Real,2}, N::Int, P::Real)
    tr, te = holdOut(N,P)
    return data[tr,:], data[te,:]
end

function holdOut(N::Int, Pval::Real, Ptest::Real) 
    if Pval + Ptest >= 1
        throw(ArgumentError("The sum of % of val and test cannot be >= 1"))
    end
    
    aux, test = holdOut(N, Ptest)
    training, validation = holdOut(length(aux), Pval/(1 - Ptest))
    training, validation = aux[training], aux[validation]
    
    return training, validation, test
end

function holdOut(data::AbstractArray{<:Real,2}, N::Int, Pval::Real, Ptest::Real)
    tr, val, te = holdOut(N, Pval, Ptest)
    return data[tr,:], data[val,:], data[te,:]
end