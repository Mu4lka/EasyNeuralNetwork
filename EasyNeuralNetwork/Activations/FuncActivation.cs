namespace EasyNeuralNetwork.Activations;

public sealed class FuncActivation : IActivationFunction
{
    private readonly Func<float, float> _func;
    private readonly Func<float, float> _derivative;

    public FuncActivation(
        Func<float, float> func,
        Func<float, float> derivative)
    {
        _func = func;
        _derivative = derivative;
    }

    public float Activate(float x)
        => _func(x);

    public float Derivative(float y)
        => _derivative(y);
}
