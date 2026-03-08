namespace EasyNeuralNetwork;

internal record LayerOption(int NeuronsCount,
    Func<float, float> ActivationFunction,
    Func<float, float> ActivationFunctionDerivative);
