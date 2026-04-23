using Pkg
Pkg.activate("./environment/")

using Random;
Random.seed!(123)
using Logging
old_logger = Logging.global_logger()
Logging.disable_logging(Logging.Warn)
try
    using CUDA
finally
    Logging.global_logger(old_logger)
end

using DelimitedFiles
using Statistics
using cuDNN
using Flux
using Flux.Losses
using Flux.Optimise: Adam

using LIBSVM
using MLJ
using MLJBase
using MLJEnsembles: EnsembleModel
using CategoricalArrays
using CategoricalArrays: CategoricalVector

using Tables
using MLJMultivariateStatsInterface
using TSne

import MLJBase: fit!, predict, machine, transform

# Load models
const SVMClassifier = MLJ.@load SVC pkg=LIBSVM verbosity=0
const ProbabilisticSVC = MLJ.@load ProbabilisticSVC pkg=LIBSVM verbosity=0
const DTClassifier = MLJ.@load DecisionTreeClassifier pkg=DecisionTree verbosity=0
const DecisionTreeClassifier = DTClassifier
const kNNClassifier = MLJ.@load KNNClassifier pkg=NearestNeighborModels verbosity=0

include("pip3.jl")
include("anns.jl")
include("utils.jl")
include("pip4.jl")
include("pip5.jl")
include("crossv_other.jl")
include("ensemble.jl")
include("dimension_reduction.jl")

###############################################################

println("="^60)
println("CHECKING GPU AVAILABILITY")
println("="^60)
if has_cuda_gpu()
    println("✓ CUDA GPU detected: $(CUDA.device())")
    println("  Device name: $(CUDA.name(CUDA.device()))")
    println("  Memory: $(round(CUDA.totalmem(CUDA.device()) / 2^30, digits=2)) GiB")
else
    println("✗ No CUDA GPU available. Using CPU.")
end
println("="^60)

###############################################################

dataset = readdlm("./iris/iris.data", ',')
inputs = Float32.(dataset[:, 1:4])
targets = dataset[:, 5]

println("Dataset loaded: $(size(inputs, 1)) instances, $(size(inputs, 2)) features")
println("Classes: ", unique(targets))

################################################################

println("\n" * "="^60)
println("NORMALIZING DATA AND PREPARING CROSS-VALIDATION")
println("="^60)

normParams = calculateZeroMeanNormalizationParameters(inputs)
normalizeZeroMean!(inputs, normParams)

k = 10
println("Creating $(k)-fold stratified cross-validation indices...")
cvIndices = crossvalidation(targets, k)

println("Verifying class distribution per fold:")
classes_unique = unique(targets)
for fold in 1:k
    fold_targets = targets[cvIndices .== fold]
    println("  Fold $fold: ", Dict(c => count(==(c), fold_targets) for c in classes_unique))
end

# Encode targets for ensemble models
targets_encoded = oneHotEncoding(targets)

################################################################
# Test ANN
################################################################

println("\n" * "="^60)
println("TESTING ANN WITH CROSS-VALIDATION")
println("="^60)

ann_hyperparams = Dict(
    "topology" => [5],
    "numExecutions" => 10,
    "maxEpochs" => 500,
    "learningRate" => 0.01,
    "validationRatio" => 0.2,
    "maxEpochsVal" => 15
)

println("Hyperparameters: ", ann_hyperparams)

res_ann = modelCrossValidation(:ANN, ann_hyperparams, (inputs, targets), cvIndices)

println("\n--- ANN RESULTS ---")
(acc_mean, acc_std), _, _, _, _, _, (f1_mean, f1_std), confMatrix = res_ann
println("Accuracy:  $(round(acc_mean*100, digits=2))% ± $(round(acc_std*100, digits=2))%")
println("F1-Score:  $(round(f1_mean, digits=4)) ± $(round(f1_std, digits=4))")
println("\nConfusion Matrix:")
for i in 1:size(confMatrix, 1)
    println("  ", join([rpad(round(confMatrix[i, j], digits=2), 8) for j in 1:size(confMatrix, 2)]))
end

################################################################
# Test SVM
################################################################

println("\n" * "="^60)
println("TESTING SVM WITH CROSS-VALIDATION")
println("="^60)

svm_hyperparams = Dict(
    "C" => 1.0,
    "kernel" => "rbf",
    "gamma" => 2.0
)

println("Hyperparameters: ", svm_hyperparams)

res_svm = modelCrossValidation(:SVC, svm_hyperparams, (inputs, targets), cvIndices)

println("\n--- SVM RESULTS ---")
(acc_mean, acc_std), _, _, _, _, _, (f1_mean, f1_std), confMatrix = res_svm
println("Accuracy:  $(round(acc_mean*100, digits=2))% ± $(round(acc_std*100, digits=2))%")
println("F1-Score:  $(round(f1_mean, digits=4)) ± $(round(f1_std, digits=4))")
println("\nConfusion Matrix:")
for i in 1:size(confMatrix, 1)
    println("  ", join([rpad(confMatrix[i, j], 8) for j in 1:size(confMatrix, 2)]))
end

################################################################
# Test Decision Tree
################################################################

println("\n" * "="^60)
println("TESTING DECISION TREE WITH CROSS-VALIDATION")
println("="^60)

dt_hyperparams = Dict(
    "max_depth" => 4
)

println("Hyperparameters: ", dt_hyperparams)

res_dt = modelCrossValidation(:DecisionTreeClassifier, dt_hyperparams, (inputs, targets), cvIndices)

println("\n--- DECISION TREE RESULTS ---")
(acc_mean, acc_std), _, _, _, _, _, (f1_mean, f1_std), confMatrix = res_dt
println("Accuracy:  $(round(acc_mean*100, digits=2))% ± $(round(acc_std*100, digits=2))%")
println("F1-Score:  $(round(f1_mean, digits=4)) ± $(round(f1_std, digits=4))")
println("\nConfusion Matrix:")
for i in 1:size(confMatrix, 1)
    println("  ", join([rpad(confMatrix[i, j], 8) for j in 1:size(confMatrix, 2)]))
end

################################################################
# Test kNN
################################################################

println("\n" * "="^60)
println("TESTING kNN WITH CROSS-VALIDATION")
println("="^60)

knn_hyperparams = Dict(
    "n_neighbors" => 3
)

println("Hyperparameters: ", knn_hyperparams)

res_knn = modelCrossValidation(:KNeighborsClassifier, knn_hyperparams, (inputs, targets), cvIndices)

println("\n--- kNN RESULTS ---")
(acc_mean, acc_std), _, _, _, _, _, (f1_mean, f1_std), confMatrix = res_knn
println("Accuracy:  $(round(acc_mean*100, digits=2))% ± $(round(acc_std*100, digits=2))%")
println("F1-Score:  $(round(f1_mean, digits=4)) ± $(round(f1_std, digits=4))")
println("\nConfusion Matrix:")
for i in 1:size(confMatrix, 1)
    println("  ", join([rpad(confMatrix[i, j], 8) for j in 1:size(confMatrix, 2)]))
end

################################################################
# COMPARISON - INDIVIDUAL MODELS
################################################################

println("\n" * "="^60)
println("INDIVIDUAL MODEL COMPARISON SUMMARY")
println("="^60)
println(rpad("Model", 25), rpad("Accuracy", 25), "F1-Score")
println("-"^75)

individual_results = [
    ("ANN [5]", res_ann),
    ("SVM (RBF, C=1)", res_svm),
    ("Decision Tree (depth=4)", res_dt),
    ("kNN (k=3)", res_knn)
]

for (name, result) in individual_results
    (acc, acc_std), _, _, _, _, _, (f1, f1_std), _ = result
    println(rpad(name, 25), 
            rpad("$(round(acc*100, digits=2))% ± $(round(acc_std*100, digits=2))%", 25),
            "$(round(f1, digits=4)) ± $(round(f1_std, digits=4))")
end

################################################################
# ENSEMBLE MODELS
################################################################

println("\n" * "="^60)
println("TESTING HOMOGENEOUS ENSEMBLE MODELS")
println("="^60)

################################################################
# Test SVM Ensemble
################################################################

println("\n" * "="^60)
println("TEST 1: SVM ENSEMBLE")
println("="^60)

ensemble_hyperparams_svm = Dict(
    "n" => 10,
    "bagging_fraction" => 0.8
)

println("Base model: SVM")
println("Base hyperparameters: ", svm_hyperparams)
println("Ensemble config: ", ensemble_hyperparams_svm)

res_svm_ensemble = trainClassEnsemble(
    :SVC,
    svm_hyperparams,
    ensemble_hyperparams_svm,
    (inputs, targets_encoded),
    cvIndices
)

println("\n--- SVM ENSEMBLE RESULTS ---")
(acc_mean, acc_std), _, _, _, _, _, (f1_mean, f1_std), confMatrix = res_svm_ensemble
println("Accuracy:  $(round(acc_mean*100, digits=2))% ± $(round(acc_std*100, digits=2))%")
println("F1-Score:  $(round(f1_mean, digits=4)) ± $(round(f1_std, digits=4))")
println("\nConfusion Matrix:")
for i in 1:size(confMatrix, 1)
    println("  ", join([rpad(confMatrix[i, j], 8) for j in 1:size(confMatrix, 2)]))
end

################################################################
# Test Decision Tree Ensemble
################################################################

println("\n" * "="^60)
println("TEST 2: DECISION TREE ENSEMBLE (Similar to Random Forest)")
println("="^60)

ensemble_hyperparams_dt = Dict(
    "n" => 20,  # More trees for better performance
    "bagging_fraction" => 0.7
)

println("Base model: Decision Tree")
println("Base hyperparameters: ", dt_hyperparams)
println("Ensemble config: ", ensemble_hyperparams_dt)

res_dt_ensemble = trainClassEnsemble(
    :DecisionTreeClassifier,
    dt_hyperparams,
    ensemble_hyperparams_dt,
    (inputs, targets_encoded),
    cvIndices
)

println("\n--- DECISION TREE ENSEMBLE RESULTS ---")
(acc_mean, acc_std), _, _, _, _, _, (f1_mean, f1_std), confMatrix = res_dt_ensemble
println("Accuracy:  $(round(acc_mean*100, digits=2))% ± $(round(acc_std*100, digits=2))%")
println("F1-Score:  $(round(f1_mean, digits=4)) ± $(round(f1_std, digits=4))")
println("\nConfusion Matrix:")
for i in 1:size(confMatrix, 1)
    println("  ", join([rpad(confMatrix[i, j], 8) for j in 1:size(confMatrix, 2)]))
end

################################################################
# Test kNN Ensemble
################################################################

println("\n" * "="^60)
println("TEST 3: kNN ENSEMBLE")
println("="^60)

knn_hyperparams_ensemble = Dict(
    "n_neighbors" => 5
)

ensemble_hyperparams_knn = Dict(
    "n" => 15,
    "bagging_fraction" => 0.75
)

println("Base model: kNN")
println("Base hyperparameters: ", knn_hyperparams_ensemble)
println("Ensemble config: ", ensemble_hyperparams_knn)

res_knn_ensemble = trainClassEnsemble(
    :KNeighborsClassifier,
    knn_hyperparams_ensemble,
    ensemble_hyperparams_knn,
    (inputs, targets_encoded),
    cvIndices
)

println("\n--- kNN ENSEMBLE RESULTS ---")
(acc_mean, acc_std), _, _, _, _, _, (f1_mean, f1_std), confMatrix = res_knn_ensemble
println("Accuracy:  $(round(acc_mean*100, digits=2))% ± $(round(acc_std*100, digits=2))%")
println("F1-Score:  $(round(f1_mean, digits=4)) ± $(round(f1_std, digits=4))")
println("\nConfusion Matrix:")
for i in 1:size(confMatrix, 1)
    println("  ", join([rpad(confMatrix[i, j], 8) for j in 1:size(confMatrix, 2)]))
end

################################################################
# COMPARISON - ENSEMBLE MODELS
################################################################

println("\n" * "="^60)
println("ENSEMBLE MODEL COMPARISON")
println("="^60)
println(rpad("Model", 30), rpad("Accuracy", 25), "F1-Score")
println("-"^80)

ensemble_results = [
    ("SVM Ensemble (n=10)", res_svm_ensemble),
    ("DT Ensemble (n=20)", res_dt_ensemble),
    ("kNN Ensemble (n=15)", res_knn_ensemble)
]

for (name, result) in ensemble_results
    local acc, acc_std, f1, f1_std
    (acc, acc_std), _, _, _, _, _, (f1, f1_std), _ = result
    println(rpad(name, 30), 
            rpad("$(round(acc*100, digits=2))% ± $(round(acc_std*100, digits=2))%", 25),
            "$(round(f1, digits=4)) ± $(round(f1_std, digits=4))")
end

################################################################
# FINAL COMPARISON - ALL MODELS
################################################################

println("\n" * "="^60)
println("FINAL COMPARISON: ALL MODELS")
println("="^60)
println(rpad("Model", 30), rpad("Accuracy", 25), "F1-Score")
println("-"^80)

all_results = [
    ("ANN [5]", res_ann),
    ("SVM (RBF, C=1)", res_svm),
    ("Decision Tree (depth=4)", res_dt),
    ("kNN (k=3)", res_knn),
    ("─"^30, nothing),  # Separator
    ("SVM Ensemble (n=10)", res_svm_ensemble),
    ("DT Ensemble (n=20)", res_dt_ensemble),
    ("kNN Ensemble (n=15)", res_knn_ensemble)
]

for (name, result) in all_results
    if result === nothing
        println(name)
    else
        local acc, acc_std, f1, f1_std
        (acc, acc_std), _, _, _, _, _, (f1, f1_std), _ = result
        println(rpad(name, 30), 
                rpad("$(round(acc*100, digits=2))% ± $(round(acc_std*100, digits=2))%", 25),
                "$(round(f1, digits=4)) ± $(round(f1_std, digits=4))")
    end
end


################################################################
# HETEROGENEOUS ENSEMBLE MODELS
################################################################

println("\n" * "="^60)
println("TESTING HETEROGENEOUS ENSEMBLE MODELS")
println("="^60)

################################################################
# Test 1: Heterogeneous Ensemble - Hard Voting (Equal Weights)
################################################################

println("\n" * "="^60)
println("TEST 1: HETEROGENEOUS ENSEMBLE - HARD VOTING (Equal Weights)")
println("="^60)

hetero_estimators = Symbol[:SVC, :DecisionTreeClassifier, :KNeighborsClassifier]
hetero_hyperparams = Dict[svm_hyperparams, dt_hyperparams, knn_hyperparams]

hetero_ensemble_config_hard = Dict(
    "voting" => :hard,
    "weights" => nothing  # Equal weights
)

println("Base models: SVM, Decision Tree, kNN")
println("Voting strategy: Hard (majority vote)")
println("Weights: Equal")

res_hetero_hard = trainClassEnsemble(
    hetero_estimators,
    hetero_hyperparams,
    hetero_ensemble_config_hard,
    (inputs, targets_encoded),
    cvIndices
)

println("\n--- HETEROGENEOUS ENSEMBLE (HARD) RESULTS ---")
(acc_mean, acc_std), _, _, _, _, _, (f1_mean, f1_std), confMatrix = res_hetero_hard
println("Accuracy:  $(round(acc_mean*100, digits=2))% ± $(round(acc_std*100, digits=2))%")
println("F1-Score:  $(round(f1_mean, digits=4)) ± $(round(f1_std, digits=4))")
println("\nConfusion Matrix:")
for i in 1:size(confMatrix, 1)
    println("  ", join([rpad(confMatrix[i, j], 8) for j in 1:size(confMatrix, 2)]))
end

################################################################
# Test 2: Heterogeneous Ensemble - Soft Voting (Equal Weights)
################################################################

println("\n" * "="^60)
println("TEST 2: HETEROGENEOUS ENSEMBLE - SOFT VOTING (Equal Weights)")
println("="^60)

hetero_ensemble_config_soft = Dict(
    "voting" => :soft,
    "weights" => nothing  # Equal weights
)

println("Base models: SVM, Decision Tree, kNN")
println("Voting strategy: Soft (average probabilities)")
println("Weights: Equal")

res_hetero_soft = trainClassEnsemble(
    hetero_estimators,
    hetero_hyperparams,
    hetero_ensemble_config_soft,
    (inputs, targets_encoded),
    cvIndices
)

println("\n--- HETEROGENEOUS ENSEMBLE (SOFT) RESULTS ---")
(acc_mean, acc_std), _, _, _, _, _, (f1_mean, f1_std), confMatrix = res_hetero_soft
println("Accuracy:  $(round(acc_mean*100, digits=2))% ± $(round(acc_std*100, digits=2))%")
println("F1-Score:  $(round(f1_mean, digits=4)) ± $(round(f1_std, digits=4))")
println("\nConfusion Matrix:")
for i in 1:size(confMatrix, 1)
    println("  ", join([rpad(confMatrix[i, j], 8) for j in 1:size(confMatrix, 2)]))
end

################################################################
# Test 3: Heterogeneous Ensemble - Soft Voting (Weighted)
################################################################

println("\n" * "="^60)
println("TEST 3: HETEROGENEOUS ENSEMBLE - SOFT VOTING (Weighted)")
println("="^60)

hetero_ensemble_config_weighted = Dict(
    "voting" => :soft,
    "weights" => [2.0, 1.0, 1.5]  # SVM=2, DT=1, kNN=1.5
)

println("Base models: SVM, Decision Tree, kNN")
println("Voting strategy: Soft (average probabilities)")
println("Weights: [SVM=2.0, DT=1.0, kNN=1.5] → Normalized: [0.44, 0.22, 0.33]")

res_hetero_weighted = trainClassEnsemble(
    hetero_estimators,
    hetero_hyperparams,
    hetero_ensemble_config_weighted,
    (inputs, targets_encoded),
    cvIndices
)

println("\n--- HETEROGENEOUS ENSEMBLE (WEIGHTED SOFT) RESULTS ---")
(acc_mean, acc_std), _, _, _, _, _, (f1_mean, f1_std), confMatrix = res_hetero_weighted
println("Accuracy:  $(round(acc_mean*100, digits=2))% ± $(round(acc_std*100, digits=2))%")
println("F1-Score:  $(round(f1_mean, digits=4)) ± $(round(f1_std, digits=4))")
println("\nConfusion Matrix:")
for i in 1:size(confMatrix, 1)
    println("  ", join([rpad(confMatrix[i, j], 8) for j in 1:size(confMatrix, 2)]))
end

################################################################
# FINAL COMPARISON - ALL MODELS (INCLUDING HETEROGENEOUS)
################################################################

println("\n" * "="^60)
println("FINAL COMPARISON: ALL MODELS (HOMOGENEOUS + HETEROGENEOUS)")
println("="^60)
println(rpad("Model", 40), rpad("Accuracy", 25), "F1-Score")
println("-"^90)

all_results_complete = [
    ("Individual Models", nothing),
    ("  ANN [5]", res_ann),
    ("  SVM (RBF, C=1)", res_svm),
    ("  Decision Tree (depth=4)", res_dt),
    ("  kNN (k=3)", res_knn),
    ("─"^40, nothing),
    ("Homogeneous Ensembles", nothing),
    ("  SVM Ensemble (n=10)", res_svm_ensemble),
    ("  DT Ensemble (n=20)", res_dt_ensemble),
    ("  kNN Ensemble (n=15)", res_knn_ensemble),
    ("─"^40, nothing),
    ("Heterogeneous Ensembles", nothing),
    ("  Hetero Hard (SVM+DT+kNN)", res_hetero_hard),
    ("  Hetero Soft Equal (SVM+DT+kNN)", res_hetero_soft),
    ("  Hetero Soft Weighted (2:1:1.5)", res_hetero_weighted)
]

for (name, result) in all_results_complete
    if result === nothing
        println(name)
    else
        local acc, acc_std, f1, f1_std
        (acc, acc_std), _, _, _, _, _, (f1, f1_std), _ = result
        println(rpad(name, 40), 
                rpad("$(round(acc*100, digits=2))% ± $(round(acc_std*100, digits=2))%", 25),
                "$(round(f1, digits=4)) ± $(round(f1_std, digits=4))")
    end
end

################################################################
# DIMENSION REDUCTION ANALYSIS
################################################################

println("\n" * "="^60)
println("TESTING DIMENSION REDUCTION TECHNIQUES")
println("="^60)

# Compare different reduction methods
dim_reduction_results = compareDimensionReduction(
    inputs, 
    targets;
    methods=[:PCA, :ICA, :LDA],
    n_components=2,
    train_ratio=0.9
)

# Test models with PCA-reduced data
if haskey(dim_reduction_results, :PCA)
    println("\n" * "="^60)
    println("TESTING MODELS WITH PCA-REDUCED DATA")
    println("="^60)
    
    pca_data = dim_reduction_results[:PCA]
    pca_train_targets = targets[pca_data.train_idx]
    pca_test_targets = targets[pca_data.test_idx]
    
    # Test with SVM
    pca_svm_acc = let
        y_train_cat = categorical(pca_train_targets)
        y_test_cat = categorical(pca_test_targets)
        
        mach = machine(SVMClassifier(kernel=LIBSVM.Kernel.RadialBasis, cost=1.0), 
                      MLJ.table(pca_data.train), y_train_cat)
        fit!(mach, verbosity=0)
        
        preds = predict(mach, MLJ.table(pca_data.test))
        MLJ.accuracy(preds, y_test_cat)
    end
    
    println("SVM with PCA: $(round(pca_svm_acc*100, digits=2))%")
end

################################################################
# DIMENSION REDUCTION ANALYSIS - SONAR DATASET
################################################################

println("\n" * "="^60)
println("LOADING SONAR DATASET FOR DIMENSION REDUCTION")
println("="^60)

# Download Sonar dataset
# using Downloads
# sonar_file = "./sonar/sonar.all_data"
# if !isfile(sonar_file)
#     mkpath("./sonar")
#     url = "https://archive.ics.uci.edu/ml/machine-learning-databases/undocumented/connectionist-bench/sonar/sonar.all-data"
#     Downloads.download(url, sonar_file)
# end
sonar_file = "./sonar/sonar.csv"

# Load Sonar data
sonar_data = readdlm(sonar_file, ',')
sonar_inputs = Float32.(sonar_data[:, 1:end-1])  # 60 features
sonar_targets = sonar_data[:, end]  # "R" or "M"

# Normalize
normalizeMinMax!(sonar_inputs)

println("Sonar dataset loaded: $(size(sonar_inputs, 1)) instances, $(size(sonar_inputs, 2)) features")
println("Classes: ", unique(sonar_targets))

# Split train/test (90/10)
Random.seed!(1234)
n_samples = size(sonar_inputs, 1)
indices = shuffle(1:n_samples)
n_train = floor(Int, 0.9 * n_samples)
train_idx = indices[1:n_train]
test_idx = indices[n_train+1:end]

sonar_train_input = sonar_inputs[train_idx, :]
sonar_test_input = sonar_inputs[test_idx, :]
sonar_train_targets = sonar_targets[train_idx]
sonar_test_targets = sonar_targets[test_idx]

println("\n" * "="^60)
println("TESTING DIMENSION REDUCTION TECHNIQUES ON SONAR")
println("="^60)

# Compare different reduction methods
sonar_dim_results = compareDimensionReduction(
    sonar_inputs, 
    sonar_targets;
    methods=[:PCA, :ICA, :LDA],
    n_components=2,
    train_ratio=0.9
)

# Test with PCA 95% variance
println("\n" * "="^60)
println("TESTING PCA WITH 95% VARIANCE RETENTION")
println("="^60)

PCA = MLJ.@load PCA pkg=MultivariateStats verbosity=0
pca_95_model = PCA(variance_ratio=0.95)
pca_95_mach = machine(pca_95_model, MLJ.table(sonar_train_input))
fit!(pca_95_mach, verbosity=0)

pca_95_train = MLJ.matrix(transform(pca_95_mach, MLJ.table(sonar_train_input)))
pca_95_test = MLJ.matrix(transform(pca_95_mach, MLJ.table(sonar_test_input)))

println("Original dimensions: $(size(sonar_train_input))")
println("PCA 95% reduced: $(size(pca_95_train))")

# Test SVM with PCA 95%
if haskey(sonar_dim_results, :PCA)
    println("\n" * "="^60)
    println("COMPARING CLASSIFIERS: ORIGINAL vs PCA-REDUCED")
    println("="^60)
    
    # Original data
    y_train = categorical(sonar_train_targets)
    y_test = categorical(sonar_test_targets)
    
    # SVM on original data
    svm_original = machine(
        SVMClassifier(kernel=LIBSVM.Kernel.RadialBasis, cost=1.0),
        MLJ.table(sonar_train_input),
        y_train
    )
    fit!(svm_original, verbosity=0)
    preds_original = predict(svm_original, MLJ.table(sonar_test_input))
    acc_original = MLJ.accuracy(preds_original, y_test)
    
    # SVM on PCA 2D
    pca_2d_data = sonar_dim_results[:PCA]
    y_train_pca = categorical(sonar_targets[pca_2d_data.train_idx])
    y_test_pca = categorical(sonar_targets[pca_2d_data.test_idx])
    
    svm_pca_2d = machine(
        SVMClassifier(kernel=LIBSVM.Kernel.RadialBasis, cost=1.0),
        MLJ.table(pca_2d_data.train),
        y_train_pca
    )
    fit!(svm_pca_2d, verbosity=0)
    preds_pca_2d = predict(svm_pca_2d, MLJ.table(pca_2d_data.test))
    acc_pca_2d = MLJ.accuracy(preds_pca_2d, y_test_pca)
    
    # SVM on PCA 95%
    svm_pca_95 = machine(
        SVMClassifier(kernel=LIBSVM.Kernel.RadialBasis, cost=1.0),
        MLJ.table(pca_95_train),
        y_train
    )
    fit!(svm_pca_95, verbosity=0)
    preds_pca_95 = predict(svm_pca_95, MLJ.table(pca_95_test))
    acc_pca_95 = MLJ.accuracy(preds_pca_95, y_test)
    
    println("\nSVM Results:")
    println("  Original data (60D):    $(round(acc_original*100, digits=2))%")
    println("  PCA 2D:                 $(round(acc_pca_2d*100, digits=2))%")
    println("  PCA 95% variance (~$(size(pca_95_train,2))D): $(round(acc_pca_95*100, digits=2))%")
end

################################################################
# DIMENSION REDUCTION ANALYSIS - SONAR
################################################################

println("\n" * "="^60)
println("UNIT 8 REPLICATION: DIMENSION REDUCTION ON SONAR")
println("="^60)

sonar_file = "./sonar/sonar.csv"
sonar_data = readdlm(sonar_file, ',')
sonar_inputs = Float32.(sonar_data[:, 1:end-1])
sonar_targets = sonar_data[:, end]

normalizeMinMax!(sonar_inputs)

println("Sonar dataset: $(size(sonar_inputs, 1)) samples, $(size(sonar_inputs, 2)) features")
println("Classes: ", unique(sonar_targets))

# Split train/test (90/10)
Random.seed!(1234)
n_samples = size(sonar_inputs, 1)
indices = shuffle(1:n_samples)
n_train = floor(Int, 0.9 * n_samples)
train_idx = indices[1:n_train]
test_idx = indices[n_train+1:end]

sonar_train = sonar_inputs[train_idx, :]
sonar_test = sonar_inputs[test_idx, :]
sonar_y_train = categorical(sonar_targets[train_idx])
sonar_y_test = categorical(sonar_targets[test_idx])

################################################################
# 1. APPLY DIMENSION REDUCTION TECHNIQUES
################################################################

println("\n" * "="^60)
println("STEP 1: APPLYING DIMENSION REDUCTION")
println("="^60)

# PCA 2D
PCA = MLJ.@load PCA pkg=MultivariateStats verbosity=0
pca_2d = PCA(maxoutdim=2)
pca_2d_mach = machine(pca_2d, MLJ.table(sonar_train))
fit!(pca_2d_mach, verbosity=0)
pca_2d_train = MLJ.matrix(transform(pca_2d_mach, MLJ.table(sonar_train)))
pca_2d_test = MLJ.matrix(transform(pca_2d_mach, MLJ.table(sonar_test)))
println("✓ PCA 2D: $(size(sonar_train)) → $(size(pca_2d_train))")

# PCA 95%
pca_95 = PCA(variance_ratio=0.95)
pca_95_mach = machine(pca_95, MLJ.table(sonar_train))
fit!(pca_95_mach, verbosity=0)
pca_95_train = MLJ.matrix(transform(pca_95_mach, MLJ.table(sonar_train)))
pca_95_test = MLJ.matrix(transform(pca_95_mach, MLJ.table(sonar_test)))
println("✓ PCA 95%: $(size(sonar_train)) → $(size(pca_95_train)) ($(size(pca_95_train,2)) components)")

# ICA 2D (may fail)
ICA = MLJ.@load ICA pkg=MultivariateStats verbosity=0
ica_result = applyICA(sonar_inputs, sonar_targets; outdim=2, train_ratio=0.9)
if !isnothing(ica_result)
    ica_2d_train, ica_2d_test = ica_result[1], ica_result[2]
    println("✓ ICA 2D: Success")
else
    ica_2d_train, ica_2d_test = nothing, nothing
    println("✗ ICA 2D: Failed to converge (expected)")
end

# LDA (1D for binary classification)
LDA = MLJ.@load LDA pkg=MultivariateStats verbosity=0
lda_model = LDA()
lda_mach = machine(lda_model, MLJ.table(convert(Matrix{Float64}, sonar_train)), sonar_y_train)
fit!(lda_mach, verbosity=0)
lda_train = MLJ.matrix(transform(lda_mach, MLJ.table(convert(Matrix{Float64}, sonar_train))))
lda_test = MLJ.matrix(transform(lda_mach, MLJ.table(convert(Matrix{Float64}, sonar_test))))
println("✓ LDA: $(size(sonar_train)) → $(size(lda_train)) (1D for 2 classes)")

################################################################
# 2. TRAIN CLASSIFIERS ON DIFFERENT REPRESENTATIONS
################################################################

println("\n" * "="^60)
println("STEP 2: TRAINING CLASSIFIERS")
println("="^60)

# Load models
SVC = MLJ.@load ProbabilisticSVC pkg=LIBSVM verbosity=0
LogReg = MLJ.@load LogisticClassifier pkg=MLJLinearModels verbosity=0
DT = MLJ.@load DecisionTreeClassifier pkg=DecisionTree verbosity=0
NB = MLJ.@load GaussianNBClassifier pkg=NaiveBayes verbosity=0

classifiers = Dict(
    "SVM" => SVC(),
    "Logistic Regression" => LogReg(),
    "Decision Tree" => DT(max_depth=4),
    "Naive Bayes" => NB()
)

# Function to evaluate
function eval_classifier(name::String, 
                        model, 
                        X_train::AbstractMatrix{<:Real}, 
                        X_test::AbstractMatrix{<:Real}, 
                        y_train::CategoricalVector, 
                        y_test::CategoricalVector)
    mach = machine(model, MLJ.table(X_train), y_train)
    fit!(mach, verbosity=0)
    preds = predict(mach, MLJ.table(X_test))
    
    if eltype(preds) <: MLJBase.UnivariateFinite
        preds = mode.(preds)
    end
    
    return MLJ.accuracy(preds, y_test)
end

# Results storage
results_table = Dict(
    "Original (60D)" => Dict{String, Float64}(),
    "PCA 2D" => Dict{String, Float64}(),
    "PCA 95% (~$(size(pca_95_train,2))D)" => Dict{String, Float64}(),
    "LDA (1D)" => Dict{String, Float64}()
)

# Evaluate all combinations
println("\nTraining classifiers...")
for (clf_name, clf_model) in classifiers
    # Original
    results_table["Original (60D)"][clf_name] = eval_classifier(
        clf_name, clf_model, sonar_train, sonar_test, sonar_y_train, sonar_y_test
    )
    
    # PCA 2D
    results_table["PCA 2D"][clf_name] = eval_classifier(
        clf_name, clf_model, pca_2d_train, pca_2d_test, sonar_y_train, sonar_y_test
    )
    
    # PCA 95%
    results_table["PCA 95% (~$(size(pca_95_train,2))D)"][clf_name] = eval_classifier(
        clf_name, clf_model, pca_95_train, pca_95_test, sonar_y_train, sonar_y_test
    )
    
    # LDA
    results_table["LDA (1D)"][clf_name] = eval_classifier(
        clf_name, clf_model, lda_train, lda_test, sonar_y_train, sonar_y_test
    )
    
    print(".")
end
println(" Done!")

################################################################
# 3. DISPLAY RESULTS
################################################################

println("\n" * "="^60)
println("RESULTS COMPARISON")
println("="^60)

# Header
representations = ["Original (60D)", "PCA 2D", "PCA 95% (~$(size(pca_95_train,2))D)", "LDA (1D)"]
model_names = ["SVM", "Logistic Regression", "Decision Tree", "Naive Bayes"]

println(rpad("Classifier", 25), join([rpad(r, 20) for r in representations]))
println("="^105)

for model_name in model_names
    row = rpad(model_name, 25)
    for rep in representations
        acc = results_table[rep][model_name]
        row *= rpad("$(round(acc*100, digits=2))%", 20)
    end
    println(row)
end

################################################################
# 4. VISUALIZATIONS
################################################################

println("\n" * "="^60)
println("GENERATING 2D PROJECTIONS")
println("="^60)

using Plots

# PCA 2D plot
p1 = scatter(
    pca_2d_train[:, 1], pca_2d_train[:, 2],
    group=sonar_y_train,
    xlabel="PC1", ylabel="PC2",
    title="PCA 2D",
    legend=:topright,
    markersize=4
)

# ICA 2D plot (if available)
if !isnothing(ica_2d_train)
    p2 = scatter(
        ica_2d_train[:, 1], ica_2d_train[:, 2],
        group=sonar_y_train,
        xlabel="IC1", ylabel="IC2",
        title="ICA 2D",
        legend=:topright,
        markersize=4
    )
else
    p2 = plot(title="ICA 2D\n(Failed to converge)")
end

# LDA 1D plot (as histogram)
p3 = histogram(
    lda_train[sonar_y_train .== levels(sonar_y_train)[1]],
    alpha=0.5,
    label=string(levels(sonar_y_train)[1]),
    xlabel="LD1",
    title="LDA 1D",
    bins=20
)
histogram!(
    p3,
    lda_train[sonar_y_train .== levels(sonar_y_train)[2]],
    alpha=0.5,
    label=string(levels(sonar_y_train)[2]),
    bins=20
)

# Combined plot
plot(p1, p2, p3, layout=(1,3), size=(1200, 400))
savefig("sonar_dimension_reduction.png")
println("✓ Plots saved to 'sonar_dimension_reduction.png'")

println("\n" * "="^60)

################################################################
# 6. BONUS: t-SNE VISUALIZATION (as in Unit 8)
################################################################

println("\n" * "="^60)
println("BONUS: t-SNE 2D PROJECTION")
println("="^60)

# Apply t-SNE (computationally expensive)
println("Computing t-SNE... (this may take a minute)")
tsne_train = tsne(convert(Matrix{Float32}, sonar_train), 2, -1, 1000, 30.0)

# Plot
p_tsne = scatter(
    tsne_train[:, 1], tsne_train[:, 2],
    group=sonar_y_train,
    xlabel="t-SNE 1", ylabel="t-SNE 2",
    title="t-SNE 2D (perplexity=30)",
    legend=:topright,
    markersize=4
)

plot!(p_tsne, size=(500, 400))
savefig("sonar_tsne.png")
println("✓ t-SNE plot saved to 'sonar_tsne.png'")

println("\nNote: t-SNE is for visualization only, not for classification")
println("      Axes have no interpretable meaning")