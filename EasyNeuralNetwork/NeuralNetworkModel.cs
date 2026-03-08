namespace EasyNeuralNetwork;

/// <summary>
/// Модель нейронной сети
/// </summary>
public class NeuralNetworkModel
{
    private Layer[] _layers;

    internal NeuralNetworkModel(
        int inputSize,
        LayerOption[] layerOptions)
    {
        List<Layer> layers = new(layerOptions.Length + 1);

        var nextInputs = inputSize;

        foreach (var innerLayer in layerOptions)
        {
            var layer = new Layer(
                innerLayer.ActivationFunction,
                innerLayer.ActivationFunctionDerivative,
                innerLayer.NeuronsCount,
                nextInputs);

            nextInputs = innerLayer.NeuronsCount;

            layers.Add(layer);
        }

        _layers = [.. layers];
    }

    private List<float> _lossHistory = new();

    /// <summary>
    /// История значения ошибки
    /// </summary>
    public IReadOnlyList<float> LossHistory => _lossHistory;

    /// <summary>
    /// Количество слоев
    /// </summary>
    public int LayerCount => _layers.Length;

    /// <summary>
    /// Количество нейронов в слое
    /// </summary>
    public decimal NeuronsCount => _layers.Select(l => l.NeuronsCount).Sum();

    /// <summary>
    /// Количество нейроных связей в моделе
    /// </summary>
    public decimal NeuronsConnections => _layers.Select(l => l.NeuronsConnections).Sum();

    /// <summary>
    /// Тренеровочных шагов за обучение
    /// </summary>
    public int TrainSteps { get; private set; }

    /// <summary>
    /// Обучать
    /// </summary>
    public void Train(float[] input,
        float[] target,
        float learningRate,
        bool enableBackward = true,
        int historyStepCount = 1)
    {
        float[] outputs = Forward(input);

        float loss = 0f;

        float[] errors = new float[outputs.Length];

        for (int i = 0; i < errors.Length; i++)
        {
            float e = target[i] - outputs[i];
            errors[i] = e;
            loss += e * e;
        }

        if(TrainSteps % historyStepCount == 0)
            _lossHistory.Add(loss / outputs.Length);

        if (enableBackward)
        {
            for (int i = _layers.Length - 1; i >= 0; i--)
            {
                errors = _layers[i].Backward(errors, learningRate);
            }
        }
        
        TrainSteps++;
    }

    public float[] Forward(float[] input)
    {
        float[] buffer1 = input;
        float[]? buffer2 = null;

        for (int i = 0; i < _layers.Length; i++)
        {
            buffer2 = _layers[i].Forward(buffer1, buffer2);
            (buffer1, buffer2) = (buffer2, buffer1);
        }

        return buffer1;
    }
}
