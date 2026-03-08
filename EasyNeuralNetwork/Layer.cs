namespace EasyNeuralNetwork;

internal class Layer
{
    private readonly Neuron[] _neurons;

    internal Layer(
        Func<float, float> activationFunction,
        Func<float, float> activationFunctionDerivative,
        int neuronsCount,
        int neuronInputs)
    {
        _neurons = new Neuron[neuronsCount];

        for (int i = 0; i < neuronsCount; i++)
            _neurons[i] = new Neuron(neuronInputs, activationFunction, activationFunctionDerivative);
    }

    public int NeuronsCount => _neurons.Length;

    public decimal NeuronsConnections => _neurons.Select(x => x.Weights.Length).Sum();

    /// <summary>
    /// Расчет направления нейронов
    /// </summary>
    public float[] Forward(float[] input, float[]? output)
    {
        if (input.Length != _neurons[0].Weights.Length)
            throw new ArgumentException("Количество входных значений не соответствует количеству входов нейрона");

        if (output == null || output.Length != _neurons.Length)
            output = new float[_neurons.Length];

        for (int i = 0; i < _neurons.Length; i++)
            output[i] = _neurons[i].Forward(input);

        return output;
    }

    /// <summary>
    /// Корректировка направления в случае ошибки
    /// </summary>
    public float[] Backward(float[] errors, float learningRate)
    {
        float[] nextErrors = new float[_neurons[0].Weights.Length];

        for (int i = 0; i < _neurons.Length; i++)
        {
            float[] weights = _neurons[i].Weights;

            float delta = _neurons[i].Backward(errors[i], learningRate);

            for (int j = 0; j < weights.Length; j++)
                nextErrors[j] += delta * weights[j];
        }

        return nextErrors;
    }
}
