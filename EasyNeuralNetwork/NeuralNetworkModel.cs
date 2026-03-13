namespace EasyNeuralNetwork;

/// <summary>
/// Модель нейронной сети
/// </summary>
public class NeuralNetworkModel
{
    private readonly Layer[] _layers;

    private readonly float[] _allWeights;
    private readonly float[] _allBias;

    private readonly float[] _mWeights;
    private readonly float[] _vWeights;

    private readonly float[] _mBias;
    private readonly float[] _vBias;

    private readonly List<float> _lossHistory = new();

    public IReadOnlyList<float> LossHistory => _lossHistory;

    public int LayerCount => _layers.Length;

    public decimal NeuronsCount => _layers.Sum(l => l.NeuronsCount);

    public decimal NeuronsConnections => _layers.Sum(l => l.NeuronsConnections);

    public int TrainSteps { get; private set; }

    internal NeuralNetworkModel(
        int inputSize,
        LayerOption[] layerOptions)
    {
        int totalWeights = 0;
        int totalBias = 0;

        int nextInputs = inputSize;

        foreach (var layer in layerOptions)
        {
            totalWeights += layer.NeuronsCount * nextInputs;
            totalBias += layer.NeuronsCount;

            nextInputs = layer.NeuronsCount;
        }

        _allWeights = new float[totalWeights];
        _allBias = new float[totalBias];

        _mWeights = new float[totalWeights];
        _vWeights = new float[totalWeights];

        _mBias = new float[totalBias];
        _vBias = new float[totalBias];

        for (int i = 0; i < _allWeights.Length; i++)
            _allWeights[i] = Random.Shared.NextSingle() * 2f - 1f;

        for (int i = 0; i < _allBias.Length; i++)
            _allBias[i] = Random.Shared.NextSingle() * 2f - 1f;

        List<Layer> layers = new(layerOptions.Length);

        int weightOffset = 0;
        int biasOffset = 0;

        nextInputs = inputSize;

        foreach (var option in layerOptions)
        {
            layers.Add(new Layer(
                option.ActivationFunction,
                _allWeights,
                _allBias,
                _mWeights,
                _vWeights,
                _mBias,
                _vBias,
                weightOffset,
                biasOffset,
                option.NeuronsCount,
                nextInputs));

            weightOffset += option.NeuronsCount * nextInputs;
            biasOffset += option.NeuronsCount;

            nextInputs = option.NeuronsCount;
        }

        _layers = [.. layers];
    }

    public void Train(
        float[] input,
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

        if (TrainSteps % historyStepCount == 0)
            _lossHistory.Add(loss / outputs.Length);

        if (enableBackward)
        {
            for (int i = _layers.Length - 1; i >= 0; i--)
                errors = _layers[i].Backward(errors, learningRate, TrainSteps + 1);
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