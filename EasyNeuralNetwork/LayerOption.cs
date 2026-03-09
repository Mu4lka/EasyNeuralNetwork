using EasyNeuralNetwork.Activations;

namespace EasyNeuralNetwork;

internal record LayerOption(
    int NeuronsCount,
    IActivationFunction ActivationFunction);
