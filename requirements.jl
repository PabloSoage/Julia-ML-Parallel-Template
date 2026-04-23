using Pkg
Pkg.activate("./environment/")

dependencies = [
    "CSV",
    "DataFrames",
    "DecisionTree",
    "DelimitedFiles",
    "FileIO",
    "Flux",
    "IJulia",
    "Images",
    "JLD2",
    "MAT",
    "MLJ",
    "MLJLinearModels",
    "MultivariateStats",
    "MLJMultivariateStatsInterface",
    "NaiveBayes",
    "Plots",
    "Pluto",
    "ScikitLearn",
    "Statistics",
    "StatsPlots",
    "TSne",
    "Tables",
    "XLSX",
    "MLJLIBSVMInterface",
    "NearestNeighborModels",
    "MLJDecisionTreeInterface",
    "LIBSVM",
    "MLJBase",
    "MLJModels",
    "MLJEnsembles",
    "EvoTrees",
    "CategoricalArrays",
    "Random",
    "MLJNaiveBayesInterface",
    "MLJModelInterface",
    "UrlDownload",
    "XGBoost"
]

Pkg.add(dependencies)

adicional_dependencies = [
    "CUDA",
    "cuDNN",
    "ProgressMeter"
]

Pkg.add(adicional_dependencies)

graphics_dependencies = [
    "Plotly",
    "PyPlot",
    "PlotlyJS",
    "GR"
]
# Pkg.add(graphics_dependencies)

extras = [
    "ImageMorphology",
    "ImageFiltering",
    "StatsBase",
    "StatsPlots",
    "Colors",
    "Distributed",
    "ImageEdgeDetection"
]
Pkg.add(extras)

# using CUDA
# CUDA.set_runtime_version!(v"12.8")