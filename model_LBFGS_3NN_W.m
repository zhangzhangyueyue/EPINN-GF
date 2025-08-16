% Model Function
function dlW = model_LBFGS_3NN_W(parameters, x, y, z, h)

    dlInput = [x; y; z; h];
    numLayers = numel(fieldnames(parameters)) / 2;
    
    % First layer
    weights = parameters.fc1_Weights;
    bias    = parameters.fc1_Bias;
    dlW = fullyconnect(dlInput, weights, bias);
    
    % Hidden layers
    for i = 2:numLayers
        nameW = "fc" + i + "_Weights";
        nameB = "fc" + i + "_Bias";
        dlW = tanh(dlW);
        weights = parameters.(nameW);
        bias    = parameters.(nameB);
        dlW = fullyconnect(dlW, weights, bias);
    end

end