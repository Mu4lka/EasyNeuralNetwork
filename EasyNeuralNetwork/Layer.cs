using EasyNeuralNetwork.Activations;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace EasyNeuralNetwork;

internal class Layer
{
    private readonly float[] _weights;
    private readonly float[] _bias;

    private readonly float[] _mWeights;
    private readonly float[] _vWeights;

    private readonly float[] _mBias;
    private readonly float[] _vBias;

    private readonly int _weightOffset;
    private readonly int _biasOffset;

    private readonly int _neurons;
    private readonly int _inputs;

    private readonly IActivationFunction _activation;

    private readonly float[] _backwardBuffer;

    private float[] _lastInput = null!;
    private float[] _lastOutput = null!;

    private const float Beta1 = 0.9f;
    private const float Beta2 = 0.999f;
    private const float Epsilon = 1e-8f;

    internal Layer(
        IActivationFunction activation,
        float[] weights,
        float[] bias,
        float[] mWeights,
        float[] vWeights,
        float[] mBias,
        float[] vBias,
        int weightOffset,
        int biasOffset,
        int neurons,
        int inputs)
    {
        _activation = activation;

        _weights = weights;
        _bias = bias;

        _mWeights = mWeights;
        _vWeights = vWeights;

        _mBias = mBias;
        _vBias = vBias;

        _weightOffset = weightOffset;
        _biasOffset = biasOffset;

        _neurons = neurons;
        _inputs = inputs;

        _backwardBuffer = new float[inputs];
    }

    public int NeuronsCount => _neurons;

    public decimal NeuronsConnections => _neurons * _inputs;

    public float[] Forward(float[] input, float[]? output)
    {
        _lastInput = input;

        if (output == null || output.Length != _neurons)
            output = new float[_neurons];

        _lastOutput = output;

        var weights = _weights;
        var bias = _bias;
        var activation = _activation;

        int simd = Vector<float>.Count;

        int offset = _weightOffset;

        for (int n = 0; n < _neurons; n++)
        {
            float sum = bias[_biasOffset + n];

            int i = 0;

            for (; i <= _inputs - simd; i += simd)
            {
                var vInput = new Vector<float>(input, i);
                var vWeight = new Vector<float>(weights, offset + i);

                sum += Vector.Dot(vInput, vWeight);
            }

            for (; i < _inputs; i++)
                sum += weights[offset + i] * input[i];

            output[n] = activation.Activate(sum);

            offset += _inputs;
        }

        return output;
    }

    public float[] Backward(float[] errors, float learningRate, int step)
    {
        var weights = _weights;
        var input = _lastInput;
        var output = _lastOutput;
        var bias = _bias;
        var activation = _activation;
        var buffer = _backwardBuffer;

        var mW = _mWeights;
        var vW = _vWeights;

        var mB = _mBias;
        var vB = _vBias;

        for (int i = 0; i < buffer.Length; i++)
            buffer[i] = 0f;

        float beta1Pow = MathF.Pow(Beta1, step);
        float beta2Pow = MathF.Pow(Beta2, step);

        int offset = _weightOffset;

        for (int n = 0; n < _neurons; n++)
        {
            float derivative = activation.Derivative(output[n]);
            float delta = errors[n] * derivative;

            int i = 0;

            for (; i < _inputs; i++)
            {
                int index = offset + i;

                float w = weights[index];

                buffer[i] += delta * w;

                float grad = delta * input[i];

                float m = mW[index] = Beta1 * mW[index] + (1 - Beta1) * grad;
                float v = vW[index] = Beta2 * vW[index] + (1 - Beta2) * grad * grad;

                float mHat = m / (1 - beta1Pow);
                float vHat = v / (1 - beta2Pow);

                weights[index] += learningRate * mHat / (MathF.Sqrt(vHat) + Epsilon);
            }

            int bIndex = _biasOffset + n;

            float gradB = delta;

            float mb = mB[bIndex] = Beta1 * mB[bIndex] + (1 - Beta1) * gradB;
            float vb = vB[bIndex] = Beta2 * vB[bIndex] + (1 - Beta2) * gradB * gradB;

            float mbHat = mb / (1 - beta1Pow);
            float vbHat = vb / (1 - beta2Pow);

            bias[bIndex] += learningRate * mbHat / (MathF.Sqrt(vbHat) + Epsilon);

            offset += _inputs;
        }

        return buffer;
    }
}