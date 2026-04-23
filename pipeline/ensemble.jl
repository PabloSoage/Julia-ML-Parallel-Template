"""
    trainClassEnsemble(estimator::Symbol, 
                      modelsHyperParameters::Dict,
                      ensembleHyperParameters::Dict,     
                      trainingDataset::Tuple{AbstractArray{<:Real,2}, AbstractArray{Bool,2}},    
                      kFoldIndices::Array{Int64,1};
                      showText::Bool=false,
                      modelInfo::Union{Nothing,NamedTuple}=nothing)

Train and evaluate a homogeneous ensemble using stratified cross-validation.
"""
function trainClassEnsemble(estimator::Symbol, 
        modelsHyperParameters::Dict,
        ensembleHyperParameters::Dict,     
        trainingDataset::Tuple{AbstractArray{<:Real,2}, AbstractArray{Bool,2}},    
        kFoldIndices::Array{Int64,1};
        showText::Bool=false,
        modelInfo::Union{Nothing,NamedTuple}=nothing)
    
    # Extract data
    inputs, targets = trainingDataset
    num_folds = maximum(kFoldIndices)
    num_classes = size(targets, 2)
    
    # Convert targets to string labels for MLJ compatibility
    if num_classes == 1
        targets_str = [t ? "Class1" : "Class0" for t in vec(targets[:, 1])]
        classes = ["Class0", "Class1"]
        num_classes = 2
    else
        class_indices = vec(mapslices(argmax, targets, dims=2))
        classes = ["Class$i" for i in 1:num_classes]
        targets_str = [classes[idx] for idx in class_indices]
    end
    
    # Initialize metric storage
    accuracyFold = zeros(num_folds)
    errorFold = zeros(num_folds)
    sensitivityFold = zeros(num_folds)
    specificityFold = zeros(num_folds)
    ppvFold = zeros(num_folds)
    npvFold = zeros(num_folds)
    f1Fold = zeros(num_folds)
    
    globalc = zeros(Int, num_classes, num_classes)
    
    # Extract ensemble parameters
    n_models = get(ensembleHyperParameters, "n", get(ensembleHyperParameters, :n, 10))
    bagging_fraction = get(ensembleHyperParameters, "bagging_fraction", 
                          get(ensembleHyperParameters, :bagging_fraction, 0.8))
    
    # Build configuration string for progress bar
    config_str = "n=$n_models, bag=$(bagging_fraction)"
    
    # Add model-specific hyperparameters to config string
    if estimator == :SVC
        kernel = get(modelsHyperParameters, "kernel", get(modelsHyperParameters, :kernel, "rbf"))
        C = get(modelsHyperParameters, "C", get(modelsHyperParameters, :C, 1.0))
        gamma = get(modelsHyperParameters, "gamma", get(modelsHyperParameters, :gamma, 2.0))
        degree = get(modelsHyperParameters, "degree", get(modelsHyperParameters, :degree, 3))
        
        if kernel == "poly"
            config_str = "$kernel C=$C deg=$degree γ=$gamma | $config_str"
        elseif kernel == "rbf"
            config_str = "$kernel C=$C γ=$gamma | $config_str"
        else
            config_str = "$kernel C=$C | $config_str"
        end
    elseif estimator == :DecisionTreeClassifier
        max_depth = get(modelsHyperParameters, "max_depth", get(modelsHyperParameters, :max_depth, 4))
        config_str = "depth=$max_depth | $config_str"
    elseif estimator == :KNeighborsClassifier
        k = get(modelsHyperParameters, "n_neighbors", get(modelsHyperParameters, :n_neighbors, 3))
        config_str = "k=$k | $config_str"
    end
    
    # Create progress bar
    if showText
        desc = if !isnothing(modelInfo)
            "$(modelInfo.model_type) [$(modelInfo.current)/$(modelInfo.total)]: "
        else
            "Bagging ($estimator): "
        end
        
        cv_progress = Progress(num_folds, dt=0.5, desc=desc,
                              barglyphs=BarGlyphs("[=> ]"), barlen=40, color=:magenta)
    end
    
    # Cross-validation loop
    for fold in 1:num_folds
        # Split data
        trainIdx = findall(!=(fold), kFoldIndices)
        testIdx = findall(==(fold), kFoldIndices)
        
        X_train = inputs[trainIdx, :]
        y_train = targets_str[trainIdx]
        X_test = inputs[testIdx, :]
        y_test = targets_str[testIdx]
        
        # Create base model with hyperparameters
        base_model = create_base_model(estimator, modelsHyperParameters)
        
        # Build ensemble
        ensemble = EnsembleModel(
            model = base_model,
            n = n_models,
            bagging_fraction = bagging_fraction,
            rng = 123
        )
        
        # Train ensemble
        mach = machine(ensemble, MLJ.table(X_train), categorical(y_train))
        MLJ.fit!(mach, verbosity=0)
        
        # Make predictions
        predictions = MLJ.predict(mach, MLJ.table(X_test))
        y_pred = mode.(predictions)
        y_pred_str = convert(Vector{String}, y_pred)
        
        # Compute metrics using confusionMatrix
        acc, err, sens, spec, ppv, npv, f1, confMat = confusionMatrix(
            y_pred_str, y_test, classes
        )
        
        # Store results
        accuracyFold[fold] = acc
        errorFold[fold] = err
        sensitivityFold[fold] = sens
        specificityFold[fold] = spec
        ppvFold[fold] = ppv
        npvFold[fold] = npv
        f1Fold[fold] = f1
        globalc .+= confMat
        
        # Update progress
        if showText
            overall_acc = mean(accuracyFold[1:fold])
            overall_f1 = mean(f1Fold[1:fold])
            
            showvalues = [
                ("Config", config_str),
                ("Fold", "$fold/$num_folds"),
                ("Fold Acc", "$(round(acc*100, digits=1))%"),
                ("Fold F1", "$(round(f1, digits=4))"),
                ("Overall Acc", "$(round(overall_acc*100, digits=1))%")
            ]
            
            update!(cv_progress, fold; showvalues=showvalues)
        end
    end
    
    if showText
        finish!(cv_progress)
    end
    
    # Return aggregated results
    return (
        (mean(accuracyFold), std(accuracyFold)),
        (mean(errorFold), std(errorFold)),
        (mean(sensitivityFold), std(sensitivityFold)),
        (mean(specificityFold), std(specificityFold)),
        (mean(ppvFold), std(ppvFold)),
        (mean(npvFold), std(npvFold)),
        (mean(f1Fold), std(f1Fold)),
        globalc
    )
end

# HETEROGENEOUS ENSEMBLE
"""
    trainClassEnsemble(estimators::AbstractArray{Symbol, 1}, 
                      modelsHyperParameters::AbstractArray{Dict, 1},
                      ensembleHyperParameters::Dict,     
                      trainingDataset::Tuple{AbstractArray{<:Real,2}, AbstractArray{Bool,2}},    
                      kFoldIndices::Array{Int64,1};
                      showText::Bool=false,
                      modelInfo::Union{Nothing,NamedTuple}=nothing)

Train and evaluate a HETEROGENEOUS ensemble using stratified cross-validation.
"""
function trainClassEnsemble(estimators::AbstractArray{Symbol, 1}, 
        modelsHyperParameters::AbstractArray{Dict, 1},
        ensembleHyperParameters::Dict,     
        trainingDataset::Tuple{AbstractArray{<:Real,2}, AbstractArray{Bool,2}},    
        kFoldIndices::Array{Int64,1};
        showText::Bool=false,
        modelInfo::Union{Nothing,NamedTuple}=nothing)
    
    @assert length(estimators) == length(modelsHyperParameters) "Number of estimators must match number of hyperparameter sets"
    
    # Extract data
    inputs, targets = trainingDataset
    num_folds = maximum(kFoldIndices)
    num_classes = size(targets, 2)
    
    # Convert targets to string labels for MLJ compatibility
    if num_classes == 1
        targets_str = [t ? "Class1" : "Class0" for t in vec(targets[:, 1])]
        classes = ["Class0", "Class1"]
        num_classes = 2
    else
        class_indices = vec(mapslices(argmax, targets, dims=2))
        classes = ["Class$i" for i in 1:num_classes]
        targets_str = [classes[idx] for idx in class_indices]
    end
    
    # Initialize metric storage
    accuracyFold = zeros(num_folds)
    errorFold = zeros(num_folds)
    sensitivityFold = zeros(num_folds)
    specificityFold = zeros(num_folds)
    ppvFold = zeros(num_folds)
    npvFold = zeros(num_folds)
    f1Fold = zeros(num_folds)
    
    globalc = zeros(Int, num_classes, num_classes)
    
    # Extract ensemble parameters
    voting = get(ensembleHyperParameters, "voting", get(ensembleHyperParameters, :voting, :hard))
    weights = get(ensembleHyperParameters, "weights", get(ensembleHyperParameters, :weights, nothing))
    
    # Create progress bar
    model_descs = String[]
    for (est, hyp) in zip(estimators, modelsHyperParameters)
        if est == :SVC
            kernel = get(hyp, "kernel", "rbf")
            C = get(hyp, "C", 1.0)
            gamma = get(hyp, "gamma", 2.0)
            degree = get(hyp, "degree", 3)
            
            if kernel == "poly"
                push!(model_descs, "SVM($kernel C=$C d=$degree γ=$gamma)")
            elseif kernel == "rbf"
                push!(model_descs, "SVM($kernel C=$C γ=$gamma)")
            else
                push!(model_descs, "SVM($kernel C=$C)")
            end
        elseif est == :DecisionTreeClassifier
            depth = get(hyp, "max_depth", 4)
            push!(model_descs, "DT(depth=$depth)")
        elseif est == :KNeighborsClassifier
            k = get(hyp, "n_neighbors", 3)
            push!(model_descs, "kNN(k=$k)")
        end
    end
    
    models_str = join(model_descs, " + ")
    
    # Build voting description
    if voting == :hard
        voting_str = "Hard"
    else
        if weights === nothing
            voting_str = "Soft (equal)"
        else
            weights_norm = weights ./ sum(weights)
            weights_str = join([round(w, digits=2) for w in weights_norm], ":")
            voting_str = "Soft ($weights_str)"
        end
    end
    
    config_str = "$voting_str | $models_str"
    
    if showText
        desc = if !isnothing(modelInfo)
            "$(modelInfo.voting_type) [$(modelInfo.current)/$(modelInfo.total)]: "
        else
            "Heterogeneous Ensemble: "
        end
        
        cv_progress = Progress(num_folds, dt=0.5, desc=desc,
                              barglyphs=BarGlyphs("[=> ]"), barlen=40, color=:magenta)
    end
    
    # Cross-validation loop
    for fold in 1:num_folds
        # Split data
        trainIdx = findall(!=(fold), kFoldIndices)
        testIdx = findall(==(fold), kFoldIndices)
        
        X_train = inputs[trainIdx, :]
        y_train = targets_str[trainIdx]
        X_test = inputs[testIdx, :]
        y_test = targets_str[testIdx]
        
        # Create base models
        base_models = [create_base_model(est, hyp) for (est, hyp) in zip(estimators, modelsHyperParameters)]
        
        # Train each base model and collect predictions
        predictions_all = []
        
        for base_model in base_models
            mach = machine(base_model, MLJ.table(X_train), categorical(y_train))
            MLJ.fit!(mach, verbosity=0)
            
            # Get predictions
            preds = MLJ.predict(mach, MLJ.table(X_test))
            push!(predictions_all, preds)
        end
        
        # Combine predictions using voting strategy
        n_samples = length(y_test)
        y_pred_str = Vector{String}(undef, n_samples)
        
        if voting == :hard
            # Hard voting: majority vote (with optional weights)
            actual_weights = weights === nothing ? fill(1.0, length(base_models)) : weights
            
            for i in 1:n_samples
                vote_counts = Dict{String, Float64}()
                
                for (j, preds) in enumerate(predictions_all)
                    pred_class = string(mode(preds[i]))
                    vote_counts[pred_class] = get(vote_counts, pred_class, 0.0) + actual_weights[j]
                end
                
                y_pred_str[i] = argmax(vote_counts)
            end
        else
            actual_weights = weights === nothing ? fill(1.0/length(base_models), length(base_models)) : weights ./ sum(weights)
            
            for i in 1:n_samples
                class_probs = Dict{String, Float64}()
                
                for (j, preds) in enumerate(predictions_all)
                    pred_dist = preds[i]
                    
                    for class in classes
                        prob = pdf(pred_dist, class)
                        class_probs[class] = get(class_probs, class, 0.0) + actual_weights[j] * prob
                    end
                end
                
                y_pred_str[i] = argmax(class_probs)
            end
        end
        
        # Compute metrics using confusionMatrix
        acc, err, sens, spec, ppv, npv, f1, confMat = confusionMatrix(
            y_pred_str, y_test, classes
        )
        
        # Store results
        accuracyFold[fold] = acc
        errorFold[fold] = err
        sensitivityFold[fold] = sens
        specificityFold[fold] = spec
        ppvFold[fold] = ppv
        npvFold[fold] = npv
        f1Fold[fold] = f1
        globalc .+= confMat
        
        # Update progress
        if showText
            overall_acc = mean(accuracyFold[1:fold])
            overall_f1 = mean(f1Fold[1:fold])
            
            showvalues = [
                ("Config", config_str),
                ("Fold", "$fold/$num_folds"),
                ("Fold Acc", "$(round(acc*100, digits=1))%"),
                ("Fold F1", "$(round(f1, digits=4))"),
                ("Overall Acc", "$(round(overall_acc*100, digits=1))%")
            ]
            
            update!(cv_progress, fold; showvalues=showvalues)
        end
    end
    
    if showText
        finish!(cv_progress)
    end
    
    # Return aggregated results
    return (
        (mean(accuracyFold), std(accuracyFold)),
        (mean(errorFold), std(errorFold)),
        (mean(sensitivityFold), std(sensitivityFold)),
        (mean(specificityFold), std(specificityFold)),
        (mean(ppvFold), std(ppvFold)),
        (mean(npvFold), std(npvFold)),
        (mean(f1Fold), std(f1Fold)),
        globalc
    )
end

"""
    create_base_model(estimator::Symbol, hyperparameters::Dict)

Create a base model instance with specified hyperparameters.
Supports: :SVC, :DecisionTreeClassifier, :KNeighborsClassifier, :ANN
"""
function create_base_model(estimator::Symbol, hyperparameters::Dict)
    if estimator == :SVC
        C = Float64(get(hyperparameters, "C", get(hyperparameters, :C, 1.0)))
        kernel_str = get(hyperparameters, "kernel", get(hyperparameters, :kernel, "rbf"))
        
        kernel = if kernel_str == "linear"
            LIBSVM.Kernel.Linear
        elseif kernel_str == "rbf"
            LIBSVM.Kernel.RadialBasis
        elseif kernel_str == "sigmoid"
            LIBSVM.Kernel.Sigmoid
        elseif kernel_str == "poly"
            LIBSVM.Kernel.Polynomial
        else
            LIBSVM.Kernel.RadialBasis
        end
        
        gamma = Float64(get(hyperparameters, "gamma", get(hyperparameters, :gamma, 2.0)))
        degree = Int32(get(hyperparameters, "degree", get(hyperparameters, :degree, 3)))
        coef0 = Float64(get(hyperparameters, "coef0", get(hyperparameters, :coef0, 0.0)))
        
        return ProbabilisticSVC(
            kernel=kernel,
            cost=C,
            gamma=gamma,
            degree=degree,
            coef0=coef0
        )
        
    elseif estimator == :DecisionTreeClassifier
        max_depth = get(hyperparameters, "max_depth", get(hyperparameters, :max_depth, 4))
        return DecisionTreeClassifier(
            max_depth=max_depth,
            rng=Random.MersenneTwister(1)
        )
        
    elseif estimator == :KNeighborsClassifier
        n_neighbors = get(hyperparameters, "n_neighbors", get(hyperparameters, :n_neighbors, 3))
        return kNNClassifier(K=n_neighbors)
        
    elseif estimator == :ANN
        # ANN cannot be used directly with MLJ's EnsembleModel
        # because trainClassANN handles its own training
        throw(ArgumentError(
            "ANN cannot be used with EnsembleModel bagging. " *
            "For ANN ensembles, use a custom implementation that trains " *
            "multiple ANNs with different random initializations or data subsets."
        ))
    else
        throw(ArgumentError("Unsupported estimator: $estimator. " *
                          "Supported types: :SVC, :DecisionTreeClassifier, :KNeighborsClassifier"))
    end
end