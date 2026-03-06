namespace EasyNeuralNetwork;

/// <summary>
/// Строитель нейроной модели любой архитектуры
/// </summary>
public class NeuralNetworkModelBuilder
{
    private int _numberOfNeuronsInInputLayer = 1;
    private int _numberOfInputsToNeuronsInInputLayer = 1;
    private int _numberOfNeuronsInOutputLayer = 1;
    private List<int> _innerLayersNeuronsCounts = [];


    public NeuralNetworkModelBuilder()
    {
    }

    /// <summary>
    /// Устанавливает количество нейронов на входящем слое
    /// </summary>
    public NeuralNetworkModelBuilder SetNumberOfNeuronsInInputLayer(int numberOfNeuronsInInputLayer)
    {
        if (numberOfNeuronsInInputLayer < 1)
            throw new ArgumentException("Количество нейронов на входящем слое дожно быть больше нуля");

        _numberOfNeuronsInInputLayer = numberOfNeuronsInInputLayer;
        return this;
    }

    /// <summary>
    /// Устанавливает количество входов у нейронов, которые находятся на входящем слое
    /// </summary>
    public NeuralNetworkModelBuilder SetNumberOfInputsToNeuronsInInputLayer(int numberOfInputsToNeuronsInInputLayer)
    {
        if (numberOfInputsToNeuronsInInputLayer < 1)
            throw new ArgumentException("Количество входов у нейронов, которые находятся на входящем слое не должно быть не менее 1");

        _numberOfInputsToNeuronsInInputLayer = numberOfInputsToNeuronsInInputLayer;
        return this;
    }

    /// <summary>
    /// Устанавливает количество нейронов на выходном слое
    /// </summary>
    public NeuralNetworkModelBuilder SetNumberOfNeuronsInOutputLayer(int numberOfNeuronsInOutputLayer)
    {
        if (numberOfNeuronsInOutputLayer < 1)
            throw new ArgumentException("Количество нейронов на выходном слое не должно быть не менее 1");

        _numberOfNeuronsInOutputLayer = numberOfNeuronsInOutputLayer;
        return this;
    }

    /// <summary>
    /// Добавление внутреннего слоя
    /// </summary>
    public NeuralNetworkModelBuilder AddInnerLayer(int countNeurons)
    {
        if (countNeurons < 1)
            throw new ArgumentException("Количество нейронов не должно быть не менее 1");

        _innerLayersNeuronsCounts.Add(countNeurons);

        return this;
    }

    /// <summary>
    /// Удалить внутренние слои
    /// </summary>
    /// <returns></returns>
    public NeuralNetworkModelBuilder RemoveInnerLayers()
    {
        _innerLayersNeuronsCounts = [];
        return this;
    }

    public NeuralNetworkModel Build()
    {
        return new NeuralNetworkModel(
            _numberOfNeuronsInInputLayer,
            _numberOfInputsToNeuronsInInputLayer,
            _numberOfNeuronsInOutputLayer,
            _innerLayersNeuronsCounts.ToArray());
    }
}