namespace EasyNeuralNetwork;

public static class ActivationFunctions
{
    public static float ReLU(float x)
        => MathF.Max(0, x);

    public static float ReLUDerivative(float x)
        => x > 0 ? 1 : 0;

    public static float Sigmoid(float sum)
        => 1f / (1f + MathF.Exp(-sum));

    public static float SigmoidDerivative(float output)
        => output * (1f - output);

    public static float Tanh(float x)
        => MathF.Tanh(x);

    public static float TanhDerivative(float output)
        => 1f - output * output;


    public static Func<float, float> GetActivationFunction(ActivationFunctionType type)
        => type switch
        {
            ActivationFunctionType.Sigmoid => Sigmoid,
            ActivationFunctionType.ReLU => ReLU,
            ActivationFunctionType.Tanh => Tanh,
            _ => throw new NotImplementedException(),
        };

    public static Func<float, float> GetActivationFunctionDerivative(ActivationFunctionType type)
         => type switch
         {
             ActivationFunctionType.Sigmoid => SigmoidDerivative,
             ActivationFunctionType.ReLU => ReLUDerivative,
             ActivationFunctionType.Tanh => TanhDerivative,
             _ => throw new NotImplementedException(),
         };
}