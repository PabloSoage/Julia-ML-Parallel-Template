# ANN construction function
function buildClassANN(numInputs::Int,topology::AbstractArray{<:Int,1},numOutputs::Int, transferFunctions::AbstractArray{<:Function,1}=fill(σ, length(topology)))
    ann = Chain()
    numInputsLayer = numInputs

    for (numOutputsLayer,transferFunc) in zip(topology,transferFunctions)
        ann = Chain(ann..., Dense(numInputsLayer, numOutputsLayer, transferFunc) );
        numInputsLayer = numOutputsLayer;
    end
    
    # Binary: 1 output with sigmoid -> values in [0,1]
    # Multi-class: N outputs with softmax -> probabilities
    if numOutputs == 1
        ann = Chain(ann..., Dense(numInputsLayer, 1, σ))  # sigmoid for binary
    else
        ann = Chain(ann..., Dense(numInputsLayer, numOutputs, identity), softmax)  # softmax for multi-class
    end
    
    return ann
end

# Training function for classification ANNs
function trainClassANN(topology::AbstractArray{<:Int,1},  
        trainingDataset::Tuple{AbstractArray{<:Real,2}, AbstractArray{Bool,2}}; 
        validationDataset::Tuple{AbstractArray{<:Real,2}, AbstractArray{Bool,2}}= 
                (Array{eltype(trainingDataset[1]),2}(undef,0,0), falses(0,0)), 
        testDataset::Tuple{AbstractArray{<:Real,2}, AbstractArray{Bool,2}}= 
                (Array{eltype(trainingDataset[1]),2}(undef,0,0), falses(0,0)), 
        transferFunctions::AbstractArray{<:Function,1}=fill(σ, length(topology)), 
        maxEpochs::Int=1000, minLoss::Real=0.0, learningRate::Real=0.01,  
        maxEpochsVal::Int=20, showText::Bool=false) 

    ann = buildClassANN(size(trainingDataset[1],2),topology,size(trainingDataset[2],2),transferFunctions)

    # Use GPU if available
    ann = to_gpu(ann)

    if showText
        println("Starting training for topology $(topology)")
        println(ann)
    end
    opt_state = Flux.setup(Adam(learningRate), ann)

    train_loss = []
    validation_loss = []
    test_loss = []

    best_ann = deepcopy(ann)
    best_val_loss = Inf
    best_epoch = 0

    # Add small epsilon to prevent log(0)
    # loss(model,in,tg) = (size(tg,1)==1 ? 
    #     Losses.binarycrossentropy(model(in),tg; eps=1.0f-7) : 
    #     Losses.crossentropy(model(in), tg; eps=1.0f-7))
    
    # Safe loss function with clipping to prevent NaN
    function safe_bce(y_pred, y_true; eps=1.0f-6)
        # Clip predictions to safe range [eps, 1-eps]
        y_pred_clipped = clamp.(y_pred, eps, 1.0f0 - eps)
        # Manual BCE calculation for better numerical stability
        return -mean(y_true .* log.(y_pred_clipped) .+ (1.0f0 .- y_true) .* log.(1.0f0 .- y_pred_clipped))
    end
    
    function safe_crossentropy(y_pred, y_true; eps=1.0f-6)
        # Clip predictions to safe range
        y_pred_clipped = clamp.(y_pred, eps, 1.0f0 - eps)
        # Normalize to ensure they sum to 1
        y_pred_norm = y_pred_clipped ./ sum(y_pred_clipped, dims=1)
        return -mean(sum(y_true .* log.(y_pred_norm), dims=1))
    end
    
    # Loss function selector
    loss(model, in, tg) = size(tg, 1) == 1 ? 
        safe_bce(model(in), tg) : 
        safe_crossentropy(model(in), tg)

    trInputst,trTargetst = trainingDataset[1]',trainingDataset[2]'
    valInputst,valTargetst = validationDataset[1]',validationDataset[2]'
    testInputst,testTargetst = testDataset[1]',testDataset[2]'

    trInputst, trTargetst = to_gpu(trInputst), to_gpu(trTargetst)
    valInputst, valTargetst = to_gpu(valInputst), to_gpu(valTargetst)
    testInputst, testTargetst = to_gpu(testInputst), to_gpu(testTargetst)

    no_val = size(validationDataset[1],1)==0
    no_test = size(testDataset[1],1)==0

    counter = 0

    if showText
        progress_bar = Progress(maxEpochs, dt=0.5, desc="Training: ", barglyphs=BarGlyphs("[=> ]"), barlen=40, color=:green)
    end

    for i = 1:maxEpochs
            Flux.train!(loss, ann, [(trInputst,trTargetst)], opt_state)

            current_train_loss = loss(ann,trInputst,trTargetst)
            push!(train_loss, current_train_loss)

            current_test_loss = 0.0
            if(!no_test)
                current_test_loss = loss(ann,testInputst,testTargetst)
                push!(test_loss, current_test_loss)
            end

            current_val_loss = 0.0
            if(!no_val)
                current_val_loss = loss(ann,valInputst,valTargetst)
                push!(validation_loss, current_val_loss)

                if(current_val_loss < best_val_loss)
                        best_ann = deepcopy(ann)
                        best_val_loss = current_val_loss
                        best_epoch = i
                        counter = 0
                else
                        counter += 1
                        if(counter >= maxEpochsVal)
                            if showText
                                finish!(progress_bar)
                                println("Early stopping at epoch 
best_epoch, val_loss: $(round(best_val_loss, digits=4)))")
                            end
                            break
                        end
                end
            end

            if showText && (i % 10 == 0 || i == 1 || counter == 0)
                if size(trTargetst,1)==1
                    train_acc = accuracy(to_cpu((ann(trInputst)[:], trTargetst[:]))...)
                    val_acc = no_val ? 0.0 : accuracy(to_cpu((ann(valInputst)[:], valTargetst[:]))...)
                    test_acc = no_test ? 0.0 : accuracy(to_cpu((ann(testInputst)[:], testTargetst[:]))...)
                else    
                    train_acc = accuracy(to_cpu((ann(trInputst)', trTargetst'))...)
                    val_acc = no_val ? 0.0 : accuracy(to_cpu((ann(valInputst)', valTargetst'))...)
                    test_acc = no_test ? 0.0 : accuracy(to_cpu((ann(testInputst)', testTargetst'))...)
                end
                showvalues = [
                    ("Epoch", "
maxEpochs"),
                    ("Train Loss", round(current_train_loss, digits=4)),
                    ("Train Acc", "$(round(train_acc*100, digits=1))%")
                ]
                
                if !no_val
                    push!(showvalues, ("Val Loss", round(current_val_loss, digits=4)))
                    push!(showvalues, ("Val Acc", "$(round(val_acc*100, digits=1))%"))
                    push!(showvalues, ("Best Epoch", best_epoch))
                    push!(showvalues, ("Patience", "
maxEpochsVal"))
                end
                
                if !no_test
                    push!(showvalues, ("Test Acc", "$(round(test_acc*100, digits=1))%"))
                end
                
                update!(progress_bar, i; showvalues = showvalues)
                # sleep(0.01)
            end

            if current_train_loss <= minLoss
                if showText
                    finish!(progress_bar)
                    println("Minimum loss reached at epoch $i")
                end
                break
            end
    end

    if showText
        finish!(progress_bar)
        if size(trTargetst,1)==1
            final_train_acc = accuracy(to_cpu((((no_val ? ann : best_ann)(trInputst))[:], trTargetst[:]))...)
            final_val_acc = no_val ? 0.0 : accuracy(to_cpu((((no_val ? ann : best_ann)(valInputst))[:], valTargetst[:]))...)
            final_test_acc = no_test ? 0.0 : accuracy(to_cpu((((no_val ? ann : best_ann)(testInputst))[:], testTargetst[:]))...)
        else
            final_train_acc = accuracy(to_cpu((((no_val ? ann : best_ann)(trInputst))', trTargetst'))...)
            final_val_acc = no_val ? 0.0 : accuracy(to_cpu((((no_val ? ann : best_ann)(valInputst))', valTargetst'))...)
            final_test_acc = no_test ? 0.0 : accuracy(to_cpu((((no_val ? ann : best_ann)(testInputst))', testTargetst'))...)
        end

        println("Training completed!")
        println("   Final Model: $(no_val ? "Last epoch" : "Best epoch $best_epoch")")
        println("   Train Accuracy: $(round(final_train_acc*100, digits=1))%")
        if !no_val
            println("   Validation Accuracy: $(round(final_val_acc*100, digits=1))%")
        end
        if !no_test
            println("   Test Accuracy: $(round(final_test_acc*100, digits=1))%")
        end
        println()
    end

    trInputst, trTargetst = nothing, nothing
    valInputst, valTargetst = nothing, nothing
    testInputst, testTargetst = nothing, nothing

    CUDA.reclaim()
    GC.gc()

    return to_cpu(no_val ? ann : best_ann), train_loss, validation_loss, test_loss
end

function trainClassANN(topology::AbstractArray{<:Int,1},  
        trainingDataset::Tuple{AbstractArray{<:Real,2}, AbstractArray{Bool,1}}; 
        validationDataset::Tuple{AbstractArray{<:Real,2}, AbstractArray{Bool,1}}= 
                    (Array{eltype(trainingDataset[1]),2}(undef,0,0), falses(0)), 
        testDataset::Tuple{AbstractArray{<:Real,2}, AbstractArray{Bool,1}}= 
                    (Array{eltype(trainingDataset[1]),2}(undef,0,0), falses(0)), 
        transferFunctions::AbstractArray{<:Function,1}=fill(σ, length(topology)), 
        maxEpochs::Int=1000, minLoss::Real=0.0, learningRate::Real=0.01,  
        maxEpochsVal::Int=20, showText::Bool=false)

        return trainClassANN(topology,(trainingDataset[1],reshape(trainingDataset[2],length(trainingDataset[2]),1)),
            validationDataset=(validationDataset[1],reshape(validationDataset[2],length(validationDataset[2]),1)),
            testDataset=(testDataset[1],reshape(testDataset[2],length(testDataset[2]),1)),
            transferFunctions=transferFunctions,maxEpochs=maxEpochs,minLoss=minLoss,learningRate=learningRate,
            maxEpochsVal=maxEpochsVal, showText=showText)
end

# Cross-validation
function ANNCrossValidation(topology::AbstractArray{<:Int,1},
        dataset::Tuple{AbstractArray{<:Real,2}, AbstractArray{<:Any,1}},
        crossValidationIndices::Array{Int64,1};
        numExecutions::Int=50,
        transferFunctions::AbstractArray{<:Function,1}=fill(σ, length(topology)),
        maxEpochs::Int=1000, minLoss::Real=0.0, learningRate::Real=0.01,
        validationRatio::Real=0, maxEpochsVal::Int=20,
        showText::Bool=false,
        modelInfo::Union{Nothing,NamedTuple}=nothing)

    inputs, targets = dataset
    classes = unique(targets)
    targets = oneHotEncoding(targets, classes)   
    num_classes = length(classes)
    num_folds = maximum(crossValidationIndices)

    # Initialize metric vectors per fold
    accuracyFold  = zeros(num_folds)
    errorFold     = zeros(num_folds)
    sensitivityFold = zeros(num_folds)
    specificityFold = zeros(num_folds)
    ppvFold       = zeros(num_folds)
    npvFold       = zeros(num_folds)
    f1Fold        = zeros(num_folds)

    globalc = zeros(Float64, num_classes, num_classes)

    # Create main progress bar for overall cross-validation
    total_iterations = num_folds * numExecutions
    if showText
        desc = if !isnothing(modelInfo)
            "ANN [$(modelInfo.current)/$(modelInfo.total)]: "
        else
            "Cross-Validation (ANN): "
        end
        
        main_progress = Progress(total_iterations, dt=0.5, desc=desc,
                                barglyphs=BarGlyphs("[=> ]"), barlen=40, color=:blue)
    end
    
    global_iteration = 0

    for fold in 1:num_folds
        trainIdx = findall(!=(fold), crossValidationIndices)
        testIdx  = findall(==(fold), crossValidationIndices)

        X_train, Y_train = inputs[trainIdx, :], targets[trainIdx, :]
        X_test,  Y_test  = inputs[testIdx, :], targets[testIdx, :]

        # Use GPU if available
        if validationRatio > 0
            N_train = size(X_train, 1)
            validationRatio_fold = validationRatio * length(crossValidationIndices) / length(trainIdx)
            
            trainSubIdx, valIdx = holdOut(N_train, validationRatio_fold)
            
            X_train_sub = X_train[trainSubIdx, :]
            Y_train_sub = Y_train[trainSubIdx, :]
            X_val = X_train[valIdx, :]
            Y_val = Y_train[valIdx, :]
            
            # Convert to GPU
            # X_train_sub = to_gpu(X_train_sub)
            # Y_train_sub = to_gpu(Y_train_sub)
            # X_val = to_gpu(X_val)
            # Y_val = to_gpu(Y_val)
        else
            # No validation: use all training data
            X_train_sub = X_train
            Y_train_sub = Y_train
            # X_train_sub = to_gpu(X_train)
            # Y_train_sub = to_gpu(Y_train)
        end

        accExec = zeros(numExecutions)
        errExec = zeros(numExecutions)
        sensExec = zeros(numExecutions)
        specExec = zeros(numExecutions)
        ppvExec = zeros(numExecutions)
        npvExec = zeros(numExecutions)
        f1Exec = zeros(numExecutions)
        confMatrices = zeros(num_classes, num_classes, numExecutions)

        for exec in 1:numExecutions
            if validationRatio > 0
                ann, _, _, _ = trainClassANN(
                    topology, 
                    (X_train_sub, Y_train_sub);
                    validationDataset=(X_val, Y_val),
                    transferFunctions=transferFunctions,
                    maxEpochs=maxEpochs,
                    minLoss=minLoss,
                    learningRate=learningRate,
                    maxEpochsVal=maxEpochsVal,
                )
            else
                ann, _, _, _ = trainClassANN(
                    topology, 
                    (X_train_sub, Y_train_sub);
                    transferFunctions=transferFunctions,
                    maxEpochs=maxEpochs,
                    minLoss=minLoss,
                    learningRate=learningRate,
                    maxEpochsVal=maxEpochsVal,
                )
            end

            outputs = ann(X_test')'

            acc, err, sens, spec, ppv, npv, f1, confMat = size(Y_test,2)==1 ? confusionMatrix(outputs[:], Y_test[:]) : confusionMatrix(outputs, Y_test)

            accExec[exec] = acc
            errExec[exec] = err
            sensExec[exec] = sens
            specExec[exec] = spec
            ppvExec[exec] = ppv
            npvExec[exec] = npv
            f1Exec[exec] = f1
            confMatrices[:, :, exec] = confMat
            
            # Update progress bar
            global_iteration += 1
            if showText
                # Calculate current fold metrics up to this execution
                fold_acc_mean = mean(accExec[1:exec])
                fold_f1_mean = mean(f1Exec[1:exec])
                
                # Calculate overall metrics up to this point
                completed_folds = fold - 1
                overall_acc = completed_folds > 0 ? 
                    (sum(accuracyFold[1:completed_folds]) + fold_acc_mean * exec / numExecutions) / (completed_folds + exec / numExecutions) :
                    fold_acc_mean
                
                showvalues = [
                    ("Fold", "$fold/$num_folds"),
                    ("Execution", "$exec/$numExecutions"),
                    ("Fold Acc", "$(round(fold_acc_mean*100, digits=1))%"),
                    ("Fold F1", "$(round(fold_f1_mean, digits=4))"),
                    ("Overall Acc", "$(round(overall_acc*100, digits=1))%")
                ]
                
                # Add topology info if available
                if !isnothing(modelInfo)
                    insert!(showvalues, 1, ("Topology", string(modelInfo.topology)))
                end
                
                update!(main_progress, global_iteration; showvalues=showvalues)
            end
        end

        accuracyFold[fold] = mean(accExec)
        errorFold[fold] = mean(errExec)
        sensitivityFold[fold] = mean(sensExec)
        specificityFold[fold] = mean(specExec)
        ppvFold[fold] = mean(ppvExec)
        npvFold[fold] = mean(npvExec)
        f1Fold[fold] = mean(f1Exec)
        meanConfMat = dropdims(mean(confMatrices, dims=3), dims=3)
        globalc .+= meanConfMat
    end

    if showText
        finish!(main_progress)
    end

    results = (
        (mean(accuracyFold), std(accuracyFold)),
        (mean(errorFold), std(errorFold)),
        (mean(sensitivityFold), std(sensitivityFold)),
        (mean(specificityFold), std(specificityFold)),
        (mean(ppvFold), std(ppvFold)),
        (mean(npvFold), std(npvFold)),
        (mean(f1Fold), std(f1Fold)),
        globalc
    )

    return results
end

# ============================================================
# GPU MEMORY CLEANUP FUNCTION
# ============================================================
"""
Frees VRAM memory on all available GPUs.
Should be called after completing GPU training.
"""
function cleanup_all_gpus()
    if has_cuda_gpu()
        current_device = CUDA.device()  # Save current device
        
        for gpu_id in 0:(length(CUDA.devices()) - 1)
            try
                CUDA.device!(gpu_id)
                CUDA.reclaim()
            catch e
                @warn "Could not reclaim GPU $gpu_id" exception=e
            end
        end
        
        # Restore original device
        CUDA.device!(current_device)
    end
    
    # Garbage collection
    GC.gc()
end