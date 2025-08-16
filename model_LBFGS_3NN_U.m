% Model Function
function dlU = model_LBFGS_3NN_U(parameters, x, y, z, h)

    dlInput = [x; y; z; h];
    numLayers = numel(fieldnames(parameters))/2;
    
    % First layer
    weights = parameters.fc1_Weights;
    bias = parameters.fc1_Bias;
    dlU = fullyconnect(dlInput,weights,bias);
    
    % Hidden layers
    for i=2:numLayers
        nameW = "fc" + i + "_Weights";
        nameB = "fc" + i + "_Bias";
        dlU = tanh(dlU);
        weights = parameters.(nameW);
        bias = parameters.(nameB);
        dlU = fullyconnect(dlU, weights, bias);
    end

end