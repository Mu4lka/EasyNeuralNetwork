namespace EasyNeuralNetwork;

public class LayerOptionBuilder
{
    private int _neuronsCount = 1;
    private Func<float, float> _activationFunction = ActivationFunctions.GetActivationFunction(ActivationFunctionType.Sigmoid);
    private Func<float, float> _activationFunctionDerivative = ActivationFunctions.GetActivationFunctionDerivative(ActivationFunctionType.Sigmoid);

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
    public LayerOptionBuilder SetActivationFunction(
        Func<float, float> activationFunction,
        Func<float, float> activationFunctionDerivative)
    {
        ArgumentNullException.ThrowIfNull(activationFunction);
        ArgumentNullException.ThrowIfNull(activationFunctionDerivative);

        _activationFunction = activationFunction;
        _activationFunctionDerivative = activationFunctionDerivative;
        return this;
    }

    /// <summary>
    /// Уствновить функцию активации и ее производную по типу 
    /// </summary>
    /// <param name="type">Тип функций</param>
    /// <returns></returns>
    public LayerOptionBuilder SetActivationFunction(
        ActivationFunctionType type)
    {
        SetActivationFunction(
            ActivationFunctions.GetActivationFunction(type),
            ActivationFunctions.GetActivationFunctionDerivative(type));

        return this;
    }

    internal LayerOption Build()
    {
        return new LayerOption(
            _neuronsCount,
            _activationFunction,
            _activationFunctionDerivative
            );
    }
}