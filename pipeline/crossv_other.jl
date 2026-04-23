function modelCrossValidation(
        modelType::Symbol, 
        modelHyperparameters::Dict,
        dataset::Tuple{AbstractArray{<:Real,2}, AbstractArray{<:Any,1}},
        crossValidationIndices::Array{Int64,1};
        showText::Bool=false,
        modelInfo::Union{Nothing,NamedTuple}=nothing)

    #modelType = :ANN, :SVC, :DecisionTreeClassifier y :KNeighborsClassifier
    #ANN -> topology
    #SVC -> C + kernel ("linear","poly", "rbf", "sigmoid"), degree, gamma, coef0
    #DTC -> max_depth
    #kNN -> n_neighbors
    
    inputs, targets = dataset
    
    # Handle ANN case
    if modelType == :ANN
        if !haskey(modelHyperparameters, "topology") && !haskey(modelHyperparameters, :topology)
            throw(ArgumentError("Missing topology parameter for ANN"))
        end
        
        topology = get(modelHyperparameters, "topology", get(modelHyperparameters, :topology, nothing))
        
        return ANNCrossValidation(
            topology,
            dataset,
            crossValidationIndices;
            numExecutions=get(modelHyperparameters, "numExecutions", get(modelHyperparameters, :numExecutions, 50)),
            transferFunctions=get(modelHyperparameters, "transferFunctions", get(modelHyperparameters, :transferFunctions, fill(σ, length(topology)))),
            maxEpochs=get(modelHyperparameters, "maxEpochs", get(modelHyperparameters, :maxEpochs, 1000)),
            minLoss=get(modelHyperparameters, "minLoss", get(modelHyperparameters, :minLoss, 0.0)),
            learningRate=get(modelHyperparameters, "learningRate", get(modelHyperparameters, :learningRate, 0.01)),
            validationRatio=get(modelHyperparameters, "validationRatio", get(modelHyperparameters, :validationRatio, 0.0)),
            maxEpochsVal=get(modelHyperparameters, "maxEpochsVal", get(modelHyperparameters, :maxEpochsVal, 20)),
            showText=showText,
            modelInfo=modelInfo
        )
    end
    
    # Convert targets to strings for MLJ compatibility
    targets_str = string.(targets)
    classes = unique(targets_str)
    num_classes = length(classes)
    num_folds = maximum(crossValidationIndices)
    
    # Initialize metric vectors
    accuracyFold = zeros(num_folds)
    errorFold = zeros(num_folds)
    sensitivityFold = zeros(num_folds)
    specificityFold = zeros(num_folds)
    ppvFold = zeros(num_folds)
    npvFold = zeros(num_folds)
    f1Fold = zeros(num_folds)
    
    globalc = zeros(Int, num_classes, num_classes)
    
    # Validate hyperparameters based on model type
    if modelType == :SVC
        if !haskey(modelHyperparameters, "C") && !haskey(modelHyperparameters, :C)
            throw(ArgumentError("Missing C parameter for SVC"))
        end
    elseif modelType == :DecisionTreeClassifier
        if !haskey(modelHyperparameters, "max_depth") && !haskey(modelHyperparameters, :max_depth)
            throw(ArgumentError("Missing max_depth parameter for DecisionTreeClassifier"))
        end
    elseif modelType == :KNeighborsClassifier
        if !haskey(modelHyperparameters, "n_neighbors") && !haskey(modelHyperparameters, :n_neighbors)
            throw(ArgumentError("Missing n_neighbors parameter for KNeighborsClassifier"))
        end
    else
        throw(ArgumentError("Invalid modelType: $modelType"))
    end
    
    # Create progress bar for cross-validation
    if showText
        desc = if !isnothing(modelInfo)
            "$(modelInfo.model_type) [$(modelInfo.current)/$(modelInfo.total)]: "
        else
            "Cross-Validation ($modelType): "
        end
        
        cv_progress = Progress(num_folds, dt=0.5, desc=desc,
                              barglyphs=BarGlyphs("[=> ]"), barlen=40, color=:blue)
    end
    
    # Cross-validation loop
    for fold in 1:num_folds
        # Split data
        trainIdx = findall(!=(fold), crossValidationIndices)
        testIdx = findall(==(fold), crossValidationIndices)
        
        X_train = inputs[trainIdx, :]
        y_train = targets_str[trainIdx]
        X_test = inputs[testIdx, :]
        y_test = targets_str[testIdx]
        
        # Create model based on type
        if modelType == :SVC
            C = Float64(get(modelHyperparameters, "C", get(modelHyperparameters, :C, 1.0)))
            kernel_str = get(modelHyperparameters, "kernel", get(modelHyperparameters, :kernel, "rbf"))
            gamma = Float64(get(modelHyperparameters, "gamma", get(modelHyperparameters, :gamma, 2.0)))
            degree = Int32(get(modelHyperparameters, "degree", get(modelHyperparameters, :degree, 3)))
            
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
            
            coef0 = Float64(get(modelHyperparameters, "coef0", get(modelHyperparameters, :coef0, 0.0)))
            
            model = SVMClassifier(
                kernel=kernel,
                cost=C,
                gamma=gamma,
                degree=degree,
                coef0=coef0
            )
            
        elseif modelType == :DecisionTreeClassifier
            max_depth = get(modelHyperparameters, "max_depth", get(modelHyperparameters, :max_depth, 4))
            model = DTClassifier(max_depth=max_depth, rng=Random.MersenneTwister(1))
            
        elseif modelType == :KNeighborsClassifier
            n_neighbors = get(modelHyperparameters, "n_neighbors", get(modelHyperparameters, :n_neighbors, 3))
            model = kNNClassifier(K=n_neighbors)
        end
        
        # Create machine and train
        mach = machine(model, MLJ.table(X_train), categorical(y_train))
        MLJ.fit!(mach, verbosity=0)
        
        # Make predictions
        if modelType == :SVC
            predictions = MLJ.predict(mach, MLJ.table(X_test))
            y_pred = convert(Vector{String}, predictions)
        else
            # For DecisionTree and kNN, use mode to get most likely class
            predictions = MLJ.predict(mach, MLJ.table(X_test))
            y_pred = convert(Vector{String}, mode.(predictions))
        end
        
        # Compute metrics using confusionMatrix
        acc, err, sens, spec, ppv, npv, f1, confMat = confusionMatrix(y_pred, y_test, classes)
        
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
            # Calculate metrics up to current fold
            overall_acc = mean(accuracyFold[1:fold])
            overall_f1 = mean(f1Fold[1:fold])
            
            # Build showvalues array
            showvalues = [
                ("Fold", "$fold/$num_folds"),
                ("Fold Acc", "$(round(acc*100, digits=1))%"),
                ("Fold F1", "$(round(f1, digits=4))"),
                ("Overall Acc", "$(round(overall_acc*100, digits=1))%")
            ]
            
            # Add model-specific information
            if !isnothing(modelInfo)
                if modelType == :SVC
                    kernel_str = get(modelHyperparameters, "kernel", "rbf")
                    C = get(modelHyperparameters, "C", 1.0)
                    
                    if kernel_str == "poly"
                        gamma = get(modelHyperparameters, "gamma", 2.0)
                        degree = get(modelHyperparameters, "degree", 3)
                        insert!(showvalues, 1, ("Config", "$kernel_str C=$C deg=$degree γ=$gamma"))
                    elseif kernel_str == "rbf"
                        gamma = get(modelHyperparameters, "gamma", 2.0)
                        insert!(showvalues, 1, ("Config", "$kernel_str C=$C γ=$gamma"))
                    else
                        insert!(showvalues, 1, ("Config", "$kernel_str C=$C"))
                    end
                elseif modelType == :DecisionTreeClassifier
                    max_depth = get(modelHyperparameters, "max_depth", 4)
                    insert!(showvalues, 1, ("Config", "depth=$max_depth"))
                elseif modelType == :KNeighborsClassifier
                    k = get(modelHyperparameters, "n_neighbors", 3)
                    insert!(showvalues, 1, ("Config", "k=$k"))
                end
            end
            
            update!(cv_progress, fold; showvalues=showvalues)
        end
    end
    
    if showText
        finish!(cv_progress)
    end
    
    # Return results in same format as ANNCrossValidation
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