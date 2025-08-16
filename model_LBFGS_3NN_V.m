% Model Function
function dlV = model_LBFGS_3NN_V(parameters, x, y, z, h)

    dlInput = [x; y; z; h];
    numLayers = numel(fieldnames(parameters)) / 2;
    
    % First layer
    weights = parameters.fc1_Weights;
    bias    = parameters.fc1_Bias;
    dlV = fullyconnect(dlInput, weights, bias);
    
    % Hidden layers
    for i = 2:numLayers
        nameW = "fc" + i + "_Weights";
        nameB = "fc" + i + "_Bias";
        dlV = tanh(dlV);
        weights = parameters.(nameW);
        bias    = parameters.(nameB);
        dlV = fullyconnect(dlV, weights, bias);
    end

end