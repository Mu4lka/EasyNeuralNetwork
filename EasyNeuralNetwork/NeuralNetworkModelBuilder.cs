namespace EasyNeuralNetwork;

/// <summary>
/// Строитель нейроной модели любой архитектуры
/// </summary>
public class NeuralNetworkModelBuilder
{
    private int _inputSize = 1;
    private List<LayerOptionBuilder> _layerOptionBuilders = [];

    /// <summary>
    /// Устанавливает количество входов
    /// </summary>
    public NeuralNetworkModelBuilder SetInputSize(int inputSize)
    {
        if (inputSize < 1)
            throw new ArgumentException("Количество входов дожно быть больше нуля");

        _inputSize = inputSize;
        return this;
    }

    /// <summary>
    /// Добавление слоя
    /// </summary>
    public NeuralNetworkModelBuilder AddLayer(Action<LayerOptionBuilder>? configureAction = null)
    {
        var innerLayerbuilder = new LayerOptionBuilder();

        if (configureAction is not null)
        {
            configureAction(innerLayerbuilder);
        }

        _layerOptionBuilders.Add(innerLayerbuilder);

        return this;
    }

    /// <summary>
    /// Удалить все слои
    /// </summary>
    /// <returns></returns>
    public NeuralNetworkModelBuilder RemoveLayers()
    {
        _layerOptionBuilders = [];
        return this;
    }

    public NeuralNetworkModel Build()
    {
        return new NeuralNetworkModel(
            _inputSize,
            [.. _layerOptionBuilders.Select(x => x.Build())]);
    }
}