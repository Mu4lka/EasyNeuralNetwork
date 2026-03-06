using System;
using System.Collections.Generic;
using System.Text;

namespace EasyNeuralNetwork;

public class Layer
{
    private Neuron[] _neurons;

    internal Layer(LayerType type, int neuronsCount, int neuronInputs)
    {
        _neurons = new Neuron[neuronsCount];

        for (int i = 0; i < neuronsCount; i++)
            _neurons[i] = new Neuron(neuronInputs);

        Type = type;
    }

    public LayerType Type { get; }

    public int NeuronsCount => _neurons.Length;

    public decimal NeuronsConnections => _neurons.Select(x => x.Weights.Length).Sum();

    /// <summary>
    /// Расчет направления нейронов
    /// </summary>
    public float[] Forward(float[] input, float[] output)
    {
        if (input.Length != _neurons[0].Weights.Length)
            throw new ArgumentException("Количество входных значений не соответствует количеству входов нейрона");

        if (output == null || output.Length != _neurons.Length)
            output = new float[_neurons.Length];

        for (int i = 0; i < _neurons.Length; i++)
            output[i] = _neurons[i].Forward(input);

        return output;
    }
}
