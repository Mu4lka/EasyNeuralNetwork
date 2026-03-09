using EasyNeuralNetwork.Activations;

namespace EasyNeuralNetwork;

public class LayerOptionBuilder
{
    private int _neuronsCount = 1;
    private IActivationFunction _activationFunction  = new SigmoidActivation();

    /// <summary>
    /// Устновить количество нейронов в слое
    /// </summary>
    /// <param name="neuronsCount">Количество</param>
    /// <exception cref="ArgumentException"></exception>
    public LayerOptionBuilder SetNeuronsCount(int neuronsCount)
    {
        if (neuronsCount < 1)
            throw new ArgumentException("Слой не может содержать меньше одного нейрона");

        _neuronsCount = neuronsCount;
        return this;
    }

    /// <summary>
    /// Уствновить функцию активации и ее производную
    /// </summary>
    /// <param name="activationFunction">Функция активации</param>
    /// <param name="activationFunctionDerivative">Производная</param>
    public LayerOptionBuilder SetActivationFunction(IActivationFunction activationFunction)
    {
        ArgumentNullException.ThrowIfNull(activationFunction);

        _activationFunction = activationFunction;
        return this;
    }

    internal LayerOption Build()
    {
        return new LayerOption(
            _neuronsCount,
            _activationFunction);
    }
}