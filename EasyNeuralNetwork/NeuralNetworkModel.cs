namespace EasyNeuralNetwork;

/// <summary>
/// Модель нейронной сети
/// </summary>
public class NeuralNetworkModel
{
    private Layer[] _layers;

    private bool isTrain = false;

    internal NeuralNetworkModel(
        int numberOfNeuronsInInputLayer,
        int numberOfInputsToNeuronsInInputLayer,
        int numberOfNeuronsInOutputLayer,
        int[] innerLayersNeuronsCounts)
    {
        Layer inputLayer = new(
            LayerType.Input,
            numberOfNeuronsInInputLayer,
            numberOfInputsToNeuronsInInputLayer);

        List<Layer> layers = [inputLayer];

        for (int i = 0; i < innerLayersNeuronsCounts.Length; i++)
        {
            var prevLayer = layers[i];

            var layer = new Layer(
                LayerType.Inner,
                innerLayersNeuronsCounts[i],
                prevLayer.NeuronsCount);

            layers.Add(layer);
        }

        layers.Add(new Layer(
            LayerType.Output,
            numberOfNeuronsInOutputLayer,
            layers.Last().NeuronsCount));

        _layers = [.. layers];
    }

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
    /// Эпоха
    /// </summary>
    public int Epoch { get; private set; }

    /// <summary>
    /// Обучать
    /// </summary>
    /// <param name="epoch">"Эпоха</param>
    /// <param name="isRetraining">Требуется ли переобучить нейронную модель</param>
    public void Train(int epoch, TrainData[] trainDatas, bool isRetraining = false)
    {
        isTrain = true;

        for (int i = 0; i < epoch; i++)
        {
            foreach (var data in trainDatas)
            {
                if (!isTrain)
                    return;

                var neuronInpunts = data.Input;
                var target = data.Target;

                var forward = Forward(neuronInpunts);

                if (!target.SequenceEqual(forward))
                {

                }
            }
            Epoch++;
        }
    }

    public void StopTrain()
    {
        isTrain = false;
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

public record struct TrainData(float[] Input, float[] Target);