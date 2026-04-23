# Unit 4.1
function confusionMatrix(outputs::AbstractArray{Bool,1}, targets::AbstractArray{Bool,1})
    # check length is the same
    @assert(size(outputs,1)==size(targets,1));

    # Confusion matrix components (all vectorized)
    TP = sum(outputs .& targets)
    TN = sum(.!outputs .& .!targets)
    FP = sum(outputs .& .!targets)
    FN = sum(.!outputs .& targets)

    # Build confusion matrix
    C = [TP FP;
         FN TN]
    # Derived calculatedc metrics
    total = TP + TN + FP + FN
    accuracy = (TP + TN) / total
    errorRate = 1 - accuracy


    # Compute metrics 
    sensitivity = TP + FN == 0 ? 0 : TP / (TP + FN)
    specificity = TN + FP == 0 ? 0 : TN / (TN + FP)
    ppv = TP + FP == 0 ? 0 : TP / (TP + FP)
    npv = TN + FN == 0 ? 0 : TN / (TN + FN)

    # Handle special cases
    ## If every pattern is a true negative, neither the sensitivity nor the positive predictive value can be calculated. 
    ## In this case the system works correctly, so these two metrics will be 1.
    if FP + FN + TP == 0 && TN > 0 # All true negatives
        sensitivity = 1.0
        ppv = 1.0
    ##  Similarly, neither the specificity nor the negative predictive value can be obtained and if every pattern is a true positive,
    ## so both metrics have to be manually set to 1.
    elseif TN + FP + FN == 0 && TP > 0  # All true positives
        specificity = 1.0
        npv = 1.0
    end;

    # F-score 
    Fscore = (sensitivity + ppv) == 0 ? 0 : 2 * (sensitivity * ppv) / (sensitivity + ppv)

    # Return all metrics
    return accuracy, errorRate, sensitivity, specificity, ppv, npv, Fscore, C
end;

function confusionMatrix(outputs::AbstractArray{<:Real,1},targets::AbstractArray{Bool,1}; threshold::Real=0.5)
    return confusionMatrix(outputs .> threshold, targets)
end;

function printConfusionMatrix(outputs::AbstractArray{Bool,1}, targets::AbstractArray{Bool,1})
    acc, err, sens, spec, ppv, npv, fscore, c = confusionMatrix(outputs, targets)

    print("=== Confusion Matrix results ===\n")


    # Print performance metrics
    print("Accuracy:              ", round(acc, digits=4), "\n")
    print("Error rate:            ", round(err, digits=4), "\n")
    print("Sensitivity (Recall):  ", round(sens, digits=4), "\n")
    print("Specificity:           ", round(spec, digits=4), "\n")
    print("PPV (Precision):       ", round(ppv, digits=4), "\n")
    print("NPV:                   ", round(npv, digits=4), "\n")
    print("F-score:               ", round(fscore, digits=4), "\n")
    print("\n    Prediction\n    +")
    for _ in 1:size(c, 2)
        print("---+")
    end;
    print("\n    |")
    for i in 0:size(c, 2)-1
        print(" ", ('A' + i), " |")
    end;
    for i in 0:size(c, 1)-1
        print("\n")
        for _ in 0:size(c, 2)
            print("+---")
        end;
        print("+\n| ", ('A'+i), " |")
        for j in 0:size(c, 2)-1
            print(" ", c[i+1,j+1], " |")
        end;
    end;
    print("\n")
    for i in 0:size(c, 2)
        print("+---")
    end;
    print("+\n")
end

function printConfusionMatrix(outputs::AbstractArray{<:Real,1}, targets::AbstractArray{Bool,1}; threshold::Real=0.5) 
    printConfusionMatrix(outputs .> threshold, targets)
end

# Unit 4.2
function confusionMatrix(outputs::AbstractArray{Bool,2}, targets::AbstractArray{Bool,2}; weighted::Bool=true)
    n_classes = size(targets, 2)
    @assert size(outputs, 2) == n_classes "Outputs y targets deben tener el mismo número de columnas."
    @assert n_classes != 2 "Las matrices con dos columnas son inválidas para esta tarea."

    # Special case: binary
    if n_classes == 1
        return confusionMatrix(vec(outputs), vec(targets))
    end

    sensitivity = zeros(n_classes)
    specificity = zeros(n_classes)
    ppv = zeros(n_classes)
    npv = zeros(n_classes)
    fscore = zeros(n_classes)

    # --- Metrics ---
    for i in 1:n_classes
        if any(targets[:, i]) 
            metrics = confusionMatrix(vec(outputs[:, i]), vec(targets[:, i]))
            sensitivity[i] = metrics[3]
            specificity[i] = metrics[4]
            ppv[i] = metrics[5]
            npv[i] = metrics[6]
            fscore[i] = metrics[7]
        end
    end

    c = [sum((targets[:, i] .== 1) .& (outputs[:, j] .== 1)) for i in 1:n_classes, j in 1:n_classes]

    # ---  macro or weighted ---
    if weighted
        class_counts = vec(sum(targets, dims=1))
        weights = class_counts ./ sum(class_counts)

        sensitivity_avg = sum(sensitivity .* weights)
        specificity_avg = sum(specificity .* weights)
        ppv_avg = sum(ppv .* weights)
        npv_avg = sum(npv .* weights)
        fscore_avg = sum(fscore .* weights)
    else
        sensitivity_avg = mean(sensitivity)
        specificity_avg = mean(specificity)
        ppv_avg = mean(ppv)
        npv_avg = mean(npv)
        fscore_avg = mean(fscore)
    end

    acc = sum(all(outputs .== targets, dims=2)) / size(outputs, 1)
    err_rate = 1 - acc

    return (
        acc,
        err_rate,
        sensitivity_avg,
        specificity_avg,
        ppv_avg,
        npv_avg,
        fscore_avg,
        c
    )
end

function confusionMatrix(outputs::AbstractArray{<:Real,2}, targets::AbstractArray{Bool,2}; threshold::Real=0.5, weighted::Bool=true)
    bool_outputs = classifyOutputs(outputs; threshold=threshold)
    return confusionMatrix(bool_outputs, targets; weighted=weighted)
end

function confusionMatrix(outputs::AbstractArray{<:Any,1}, targets::AbstractArray{<:Any,1}, classes::AbstractArray{<:Any,1}; weighted::Bool=true)
    @assert length(outputs) == length(targets) 
    @assert all(in.(outputs, Ref(classes)))
    @assert all(in.(targets, Ref(classes))) 

    onehot_outputs = oneHotEncoding(outputs, classes)
    onehot_targets = oneHotEncoding(targets, classes)
    return confusionMatrix(onehot_outputs, onehot_targets; weighted=weighted)
end

function confusionMatrix(outputs::AbstractArray{<:Any,1}, targets::AbstractArray{<:Any,1}; weighted::Bool=true)
    @assert length(outputs) == length(targets)
    classes = unique(vcat(targets, outputs))
    return confusionMatrix(outputs, targets, classes; weighted=weighted)
end

function printConfusionMatrix(outputs::AbstractArray{Bool,2}, targets::AbstractArray{Bool,2}; weighted::Bool=true)
    acc, err, sens, spec, ppv, npv, fscore, c = confusionMatrix(outputs, targets; weighted=weighted)

    println("=== Confusion Matrix Results ===")
    println("Accuracy:              ", round(acc, digits=4))
    println("Error rate:            ", round(err, digits=4))
    println("Sensitivity (Recall):  ", round(sens, digits=4))
    println("Specificity:           ", round(spec, digits=4))
    println("PPV (Precision):       ", round(ppv, digits=4))
    println("NPV:                   ", round(npv, digits=4))
    println("F-score:               ", round(fscore, digits=4))
    println("\nConfusion Matrix:")

    n_classes = size(c, 1)

    print("     |")
    for j in 1:n_classes
        print(" ", Char('A' + j - 1), " |")
    end
    println("\n" * "-----"^(n_classes+1))

    for i in 1:n_classes
        print(Char('A' + i - 1), " | ")
        for j in 1:n_classes
            print(rpad(c[i, j], 3), " | ")
        end
        println()
    end
end

function printConfusionMatrix(outputs::AbstractArray{<:Real,2}, targets::AbstractArray{Bool,2}; weighted::Bool=true)
    bool_outputs = classifyOutputs(outputs; threshold=0.5)
    acc, err, sens, spec, ppv, npv, fscore, c = confusionMatrix(bool_outputs, targets; weighted=weighted)

    println("=== Confusion Matrix Results ===")
    println("Accuracy:              ", round(acc, digits=4))
    println("Error rate:            ", round(err, digits=4))
    println("Sensitivity (Recall):  ", round(sens, digits=4))
    println("Specificity:           ", round(spec, digits=4))
    println("PPV (Precision):       ", round(ppv, digits=4))
    println("NPV:                   ", round(npv, digits=4))
    println("F-score:               ", round(fscore, digits=4))

    println("\nConfusion Matrix:")
    n_classes = size(c, 1)

    print("     |")
    for j in 1:n_classes
        print(" ", Char('A' + j - 1), " |")
    end
    println("\n" * "-----"^(n_classes+1))

    for i in 1:n_classes
        print(Char('A' + i - 1), " | ")
        for j in 1:n_classes
            print(rpad(c[i, j], 3), " | ")
        end
        println()
    end
end

function printConfusionMatrix(outputs::AbstractArray{<:Any,1}, targets::AbstractArray{<:Any,1}, classes::AbstractArray{<:Any,1}; weighted::Bool=true)
    acc, err, sens, spec, ppv, npv, fscore, c = confusionMatrix(outputs, targets, classes; weighted=weighted)

    println("=== Confusion Matrix Results ===")
    println("Accuracy:              ", round(acc, digits=4))
    println("Error rate:            ", round(err, digits=4))
    println("Sensitivity (Recall):  ", round(sens, digits=4))
    println("Specificity:           ", round(spec, digits=4))
    println("PPV (Precision):       ", round(ppv, digits=4))
    println("NPV:                   ", round(npv, digits=4))
    println("F-score:               ", round(fscore, digits=4))

    println("\nConfusion Matrix:")
    n_classes = length(classes)

    print("     |")
    for j in 1:n_classes
        print(" ", classes[j], " |")
    end
    println("\n" * "-----"^(n_classes+1))

    for i in 1:n_classes
        print(classes[i], " | ")
        for j in 1:n_classes
            print(rpad(c[i, j], 3), " | ")
        end
        println()
    end
end

function printConfusionMatrix(outputs::AbstractArray{<:Any,1}, targets::AbstractArray{<:Any,1}; weighted::Bool=true)

    classes = unique(vcat(targets, outputs))
    acc, err, sens, spec, ppv, npv, fscore, c = confusionMatrix(outputs, targets, classes; weighted=weighted)

    println("=== Confusion Matrix Results ===")
    println("Accuracy:              ", round(acc, digits=4))
    println("Error rate:            ", round(err, digits=4))
    println("Sensitivity (Recall):  ", round(sens, digits=4))
    println("Specificity:           ", round(spec, digits=4))
    println("PPV (Precision):       ", round(ppv, digits=4))
    println("NPV:                   ", round(npv, digits=4))
    println("F-score:               ", round(fscore, digits=4))

    println("\nConfusion Matrix:")
    n_classes = length(classes)

    print("     |")
    for j in 1:n_classes
        print(" ", classes[j], " |")
    end
    println("\n" * "-----"^(n_classes+1))

    for i in 1:n_classes
        print(classes[i], " | ")
        for j in 1:n_classes
            print(rpad(c[i, j], 3), " | ")
        end
        println()
    end
end