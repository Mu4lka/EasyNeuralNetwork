using System.Runtime.CompilerServices;

namespace EasyNeuralNetwork.Activations;

public sealed class SigmoidActivation : IActivationFunction
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float Activate(float x)
        => 1f / (1f + MathF.Exp(-x));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float Derivative(float y)
        => y * (1f - y);
}
