namespace EasyNeuralNetwork;

/// <summary>
/// Нейрон
/// </summary>
public class Neuron
{
    private float[] _weights;
    private float _bias;
    /// <summary>
    /// Смещение
    /// </summary>
    public float[] Weights => _weights;

    internal Neuron(int countInputs)
    {
        _weights = new float[countInputs];

        for (int i = 0; i < countInputs; i++)
            _weights[i] = NextRandomFloat();

        _bias = NextRandomFloat();
    }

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

        float sum = _bias;

        var weights = _weights;
        var len = weights.Length;

        for (int i = 0; i < len; i++)
            sum += weights[i] * input[i];

        return Sigmoid(sum);
    }

    private static float Sigmoid(float sum)
        => 1f / (1f + MathF.Exp(-sum));

    /// <summary>
    /// Возращает следующиее псевдо-рандомное число от -1 до 1
    /// </summary>
    private static float NextRandomFloat()
        => Random.Shared.NextSingle() * 2f - 1f;
}