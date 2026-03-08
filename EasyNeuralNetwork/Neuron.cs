namespace EasyNeuralNetwork;

/// <summary>
/// Нейрон
/// </summary>
internal class Neuron
{
    private readonly float[] _weights;

    /// <summary>
    /// Смещение
    /// </summary>
    private float _bias;
    private float _lastOutput;
    private float[] _lastInputs = null!;
    private Func<float, float> _activationFunction;
    private Func<float, float> _activationFunctionDerivative;

    internal Neuron(
        int countInputs,
        Func<float, float> activationFunction,
        Func<float, float> activationFunctionDerivative)
    {
        _weights = new float[countInputs];
        _activationFunction = activationFunction;
        _activationFunctionDerivative = activationFunctionDerivative;

        for (int i = 0; i < countInputs; i++)
            _weights[i] = NextRandomFloat();

        _bias = NextRandomFloat();
    }

    public float[] Weights => _weights;

    /// <summary>
    /// Расчет направления
    /// </summary>
    /// <param name="input"></param>
    /// <returns></returns>
    /// <exception cref="ArgumentException"></exception>
    public float Forward(float[] input)
    {
        if (input.Length != _weights.Length)
            throw new ArgumentException("Количество входных значений не соответствует количеству весов нейрона");

        _lastInputs = input;

        float sum = _bias;

        for (int i = 0; i < _weights.Length; i++)
            sum += _weights[i] * input[i];

        _lastOutput = _activationFunction(sum);
        return _lastOutput;
    }

    public float Backward(float error, float learningRate, float regularizationRate = 0.001f)
    {
        float derivative = _activationFunctionDerivative(_lastOutput);

        float delta = error * derivative;

        // Обновление весов
        for (int i = 0; i < _weights.Length; i++)
        {
            // L2 регуляризация
            float reg = regularizationRate * _weights[i];

            _weights[i] += learningRate * (delta * _lastInputs[i] - reg);
        }

        _bias += learningRate * delta;

        return delta;
    }

    /// <summary>
    /// Возращает следующее псевдо-рандомное число от -1 до 1
    /// </summary>
    private static float NextRandomFloat()
        => Random.Shared.NextSingle() * 2f - 1f;
}