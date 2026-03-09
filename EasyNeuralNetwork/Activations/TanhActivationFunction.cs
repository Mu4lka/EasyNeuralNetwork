using System.Runtime.CompilerServices;

namespace EasyNeuralNetwork.Activations;

public sealed class TanhActivationFunction : IActivationFunction
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float Activate(float x)
       => MathF.Tanh(x);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float Derivative(float y)
        => 1f - y * y;
}