"""
Dimension Reduction techniques for ML pipeline
Based on Unit 8 - Dimension Reduction
"""

################################################################
# PCA (Principal Component Analysis)
################################################################

"""
    applyPCA(inputs::AbstractArray{<:Real,2}, targets::AbstractArray{<:Any,1};
             variance_ratio::Union{Nothing,Real}=nothing,
             maxoutdim::Union{Nothing,Int}=nothing,
             method::Symbol=:auto,
             whiten::Bool=false)

Apply PCA dimensionality reduction to input data.
"""
function applyPCA(inputs::AbstractArray{<:Real,2}, targets::AbstractArray{<:Any,1};
                  variance_ratio::Union{Nothing,Real}=nothing,
                  maxoutdim::Union{Nothing,Int}=nothing,
                  method::Symbol=:auto,
                  whiten::Bool=false,
                  train_ratio::Real=0.9)
    
    @assert !isnothing(variance_ratio) || !isnothing(maxoutdim) "Must specify either variance_ratio or maxoutdim"
    
    PCA = MLJ.@load PCA pkg=MultivariateStats verbosity=0
    
    n_samples = size(inputs, 1)
    indices = shuffle(1:n_samples)
    n_train = floor(Int, train_ratio * n_samples)
    train_idx = indices[1:n_train]
    test_idx = indices[n_train+1:end]
    
    X_train = inputs[train_idx, :]
    X_test = inputs[test_idx, :]
    
    if !isnothing(variance_ratio)
        pca_model = PCA(variance_ratio=variance_ratio, method=method)
    else
        pca_model = PCA(maxoutdim=maxoutdim, method=method)
    end
    
    train_table = MLJ.table(X_train)
    test_table = MLJ.table(X_test)
    
    pca_mach = machine(pca_model, train_table)
    fit!(pca_mach, verbosity=0)
    
    train_transformed = MLJ.matrix(transform(pca_mach, train_table))
    test_transformed = MLJ.matrix(transform(pca_mach, test_table))
    
    println("  Original dimensions: $(size(inputs))")
    println("  Train reduced: $(size(train_transformed)), Test reduced: $(size(test_transformed))")
    
    return train_transformed, test_transformed, pca_model, pca_mach, train_idx, test_idx
end

################################################################
# ICA (Independent Component Analysis)
################################################################

"""
    applyICA(inputs::AbstractArray{<:Real,2}, targets::AbstractArray{<:Any,1};
             outdim::Int=2,
             alg::Symbol=:parallel,
             maxiter::Int=1000,
             tol::Float64=1e-8)

Apply ICA dimensionality reduction to input data.

# Note
ICA may fail to converge on certain datasets, especially high-dimensional ones like Sonar.
This is documented behavior in Unit 8 and is expected.
"""
function applyICA(inputs::AbstractArray{<:Real,2}, targets::AbstractArray{<:Any,1};
                  outdim::Int=2,
                  alg::Symbol=:parallel,
                  maxiter::Int=1000,
                  tol::Float64=1e-8,
                  train_ratio::Real=0.9)
    
    ICA = MLJ.@load ICA pkg=MultivariateStats verbosity=0
    
    n_samples = size(inputs, 1)
    indices = shuffle(1:n_samples)
    n_train = floor(Int, train_ratio * n_samples)
    train_idx = indices[1:n_train]
    test_idx = indices[n_train+1:end]
    
    X_train = inputs[train_idx, :]
    X_test = inputs[test_idx, :]
    
    ica_model = ICA(outdim=outdim, alg=alg, maxiter=maxiter, tol=tol)
    
    train_table = MLJ.table(X_train)
    test_table = MLJ.table(X_test)
    
    ica_mach = machine(ica_model, train_table)
    
    # Suppress MLJBase error logging temporarily
    old_logger = Logging.global_logger()
    Logging.disable_logging(Logging.Error)
    
    local success = false
    local train_transformed, test_transformed
    
    try
        fit!(ica_mach, verbosity=0)
        
        train_transformed = MLJ.matrix(transform(ica_mach, train_table))
        test_transformed = MLJ.matrix(transform(ica_mach, test_table))
        
        success = true
        
    catch e
        # Extract convergence info from error message
        err_msg = sprint(showerror, e)
        
        # Parse last change and tolerance from error
        if contains(err_msg, "converge")
            # Extract numbers from error message
            last_change_match = match(r"Last change \(([0-9.]+)\)", err_msg)
            tol_match = match(r"tolerance \(([0-9.e-]+)\)", err_msg)
            
            last_change = !isnothing(last_change_match) ? parse(Float64, last_change_match.captures[1]) : NaN
            tol_val = !isnothing(tol_match) ? parse(Float64, tol_match.captures[1]) : tol
            
            # Calculate approximate precision achieved
            precision_pct = isnan(last_change) ? 0.0 : max(0, (1 - last_change) * 100)
            
            println("  ⚠ ICA failed to converge after $maxiter iterations")
            if !isnan(last_change)
                println("  → Last change: $(round(last_change, digits=6)) (tolerance: $(tol_val))")
                println("  → Approximate precision achieved: $(round(precision_pct, digits=2))%")
            end
            println("  → This is a known limitation for high-dimensional datasets (see Unit 8)")
        else
            # Unexpected error
            println("  ⚠ ICA failed with unexpected error:")
            println("  → ", sprint(showerror, e))
        end
    finally
        # Restore original logger
        Logging.global_logger(old_logger)
    end
    
    if success
        println("  Original dimensions: $(size(inputs))")
        println("  Train reduced: $(size(train_transformed)), Test reduced: $(size(test_transformed))")
        return train_transformed, test_transformed, ica_model, ica_mach, train_idx, test_idx
    else
        return nothing
    end
end

################################################################
# LDA (Linear Discriminant Analysis)
################################################################

"""
    applyLDA(inputs::AbstractArray{<:Real,2}, targets::AbstractArray{<:Any,1};
             method::Symbol=:gevd,
             regcoef::Float64=0.0,
             outdim::Union{Nothing,Int}=nothing)

Apply LDA dimensionality reduction to input data.
"""
function applyLDA(inputs::AbstractArray{<:Real,2}, targets::AbstractArray{<:Any,1};
                  method::Symbol=:gevd,
                  regcoef::Float64=0.0,
                  outdim::Union{Nothing,Int}=nothing,
                  train_ratio::Real=0.9)
    
    LDA = MLJ.@load LDA pkg=MultivariateStats verbosity=0
    
    n_samples = size(inputs, 1)
    indices = shuffle(1:n_samples)
    n_train = floor(Int, train_ratio * n_samples)
    train_idx = indices[1:n_train]
    test_idx = indices[n_train+1:end]
    
    X_train = convert(Matrix{Float64}, inputs[train_idx, :])
    X_test = convert(Matrix{Float64}, inputs[test_idx, :])
    y_train = categorical(targets[train_idx])
    y_test = categorical(targets[test_idx])
    
    if isnothing(outdim)
        lda_model = LDA(method=method, regcoef=regcoef)
    else
        lda_model = LDA(method=method, regcoef=regcoef, outdim=outdim)
    end
    
    lda_mach = machine(lda_model, MLJ.table(X_train), y_train)
    fit!(lda_mach, verbosity=0)
    
    train_transformed = MLJ.matrix(transform(lda_mach, MLJ.table(X_train)))
    test_transformed = MLJ.matrix(transform(lda_mach, MLJ.table(X_test)))
    
    println("  Original dimensions: $(size(inputs))")
    println("  Train reduced: $(size(train_transformed)), Test reduced: $(size(test_transformed))")
    
    return train_transformed, test_transformed, lda_model, lda_mach, train_idx, test_idx
end

################################################################
# t-SNE (t-Distributed Stochastic Neighbor Embedding)
################################################################

"""
    applyTSNE(inputs::AbstractArray{<:Real,2}, targets::AbstractArray{<:Any,1};
              no_dims::Int=2,
              perplexity::Int=30,
              max_iter::Int=1000,
              learning_rate::Real=200.0)

Apply t-SNE dimensionality reduction to input data.
Note: t-SNE is applied independently to train and test sets.
"""
function applyTSNE(inputs::AbstractArray{<:Real,2}, targets::AbstractArray{<:Any,1};
                   no_dims::Int=2,
                   perplexity::Int=30,
                   max_iter::Int=1000,
                   learning_rate::Real=200.0,
                   train_ratio::Real=0.9)
    
    n_samples = size(inputs, 1)
    indices = shuffle(1:n_samples)
    n_train = floor(Int, train_ratio * n_samples)
    train_idx = indices[1:n_train]
    test_idx = indices[n_train+1:end]
    
    X_train = convert(Matrix{Float32}, inputs[train_idx, :])
    X_test = convert(Matrix{Float32}, inputs[test_idx, :])
    
    println("  Computing t-SNE for training set...")
    train_transformed = tsne(X_train, no_dims, -1, max_iter, perplexity)
    
    println("  Computing t-SNE for test set...")
    test_transformed = tsne(X_test, no_dims, -1, max_iter, perplexity)
    
    println("  Original dimensions: $(size(inputs))")
    println("  Train reduced: $(size(train_transformed)), Test reduced: $(size(test_transformed))")
    
    return train_transformed, test_transformed, train_idx, test_idx
end

################################################################
# Comparison function
################################################################

"""
    compareDimensionReduction(inputs::AbstractArray{<:Real,2}, 
                             targets::AbstractArray{<:Any,1};
                             methods::Vector{Symbol}=[:PCA, :ICA, :LDA],
                             n_components::Int=2)

Compare multiple dimensionality reduction techniques.
"""
function compareDimensionReduction(inputs::AbstractArray{<:Real,2}, 
                                  targets::AbstractArray{<:Any,1};
                                  methods::Vector{Symbol}=[:PCA, :ICA, :LDA],
                                  n_components::Int=2,
                                  train_ratio::Real=0.9)
    
    results = Dict{Symbol, Any}()
    
    for method in methods
        println("\n" * "="^60)
        println("Applying $method...")
        println("="^60)
        
        try
            if method == :PCA
                result = applyPCA(
                    inputs, targets; 
                    maxoutdim=n_components,
                    train_ratio=train_ratio
                )
                train_t, test_t, model, mach, tr_idx, te_idx = result
                results[method] = (train=train_t, test=test_t, model=model, 
                                  mach=mach, train_idx=tr_idx, test_idx=te_idx)
                println("✓ Success!")
                
            elseif method == :ICA
                result = applyICA(
                    inputs, targets; 
                    outdim=n_components,
                    train_ratio=train_ratio
                )
                if !isnothing(result)
                    train_t, test_t, model, mach, tr_idx, te_idx = result
                    results[method] = (train=train_t, test=test_t, model=model, 
                                      mach=mach, train_idx=tr_idx, test_idx=te_idx)
                    println("✓ Success!")
                end
                
            elseif method == :LDA
                max_lda_dims = min(n_components, length(unique(targets))-1)
                train_t, test_t, model, mach, tr_idx, te_idx = applyLDA(
                    inputs, targets; 
                    outdim=max_lda_dims,
                    train_ratio=train_ratio
                )
                results[method] = (train=train_t, test=test_t, model=model, 
                                  mach=mach, train_idx=tr_idx, test_idx=te_idx)
                println("✓ Success!")
                
            elseif method == :TSNE
                train_t, test_t, tr_idx, te_idx = applyTSNE(
                    inputs, targets; 
                    no_dims=n_components,
                    train_ratio=train_ratio
                )
                results[method] = (train=train_t, test=test_t, 
                                  train_idx=tr_idx, test_idx=te_idx)
                println("✓ Success!")
                
            else
                @warn "Unknown method: $method"
            end
            
        catch e
            @warn "Unexpected error in $method"
            println("  Error: ", sprint(showerror, e))
        end
    end
    
    return results
end

################################################################
# Visualization utilities
################################################################

"""
    plotDimensionReduction(transformed_data::Dict, targets::AbstractArray;
                          class_names::Union{Nothing,Vector{String}}=nothing)

Plot 2D projections from multiple dimensionality reduction techniques.
"""
function plotDimensionReduction(transformed_data::Dict, targets::AbstractArray;
                               class_names::Union{Nothing,Vector{String}}=nothing)
    
    if !isdefined(Main, :Plots)
        error("Plots.jl must be loaded to use this function. Run: using Plots")
    end
    
    n_methods = length(transformed_data)
    n_cols = min(3, n_methods)
    n_rows = ceil(Int, n_methods / n_cols)
    
    p = Main.Plots.plot(layout=(n_rows, n_cols), size=(400*n_cols, 400*n_rows))
    
    subplot_idx = 1
    for (method, data) in transformed_data
        train_data = data.train
        train_idx = data.train_idx
        
        if size(train_data, 2) >= 2
            train_targets = targets[train_idx]
            target_labels = string.(train_targets)
            
            Main.Plots.scatter!(
                p[subplot_idx],
                train_data[:, 1], train_data[:, 2],
                group=target_labels,
                xlabel="Component 1",
                ylabel="Component 2",
                title=string(method),
                legend=:topright,
                markersize=4
            )
        else
            @warn "Method $method has less than 2 dimensions, skipping visualization"
        end
        
        subplot_idx += 1
    end
    
    return p
end