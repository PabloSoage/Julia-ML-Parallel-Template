function has_cuda_gpu()
    return CUDA.functional()
end

function to_gpu(data)
    if has_cuda_gpu()
        return gpu(data)
    else
        return data
    end
end

function to_cpu(data)
    return cpu(data)
end