using System.Runtime.CompilerServices;

namespace EasyNeuralNetwork.Activations;

public sealed class ReluActivation : IActivationFunction
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float Activate(float x)
        => MathF.Max(0, x);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float Derivative(float y)
        => y > 0 ? 1 : 0;
}
