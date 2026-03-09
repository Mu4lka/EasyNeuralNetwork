using EasyNeuralNetwork.Activations;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace EasyNeuralNetwork;

internal class Layer
{
    private readonly float[] _weights;
    private readonly float[] _bias;

    private readonly int _weightOffset;
    private readonly int _biasOffset;

    private readonly int _neurons;
    private readonly int _inputs;

    private readonly IActivationFunction _activation;

    private readonly float[] _backwardBuffer;

    private float[] _lastInput = null!;
    private float[] _lastOutput = null!;

    internal Layer(
        IActivationFunction activation,
        float[] weights,
        float[] bias,
        int weightOffset,
        int biasOffset,
        int neurons,
        int inputs)
    {
        _activation = activation;

        _weights = weights;
        _bias = bias;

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

    public float[] Backward(float[] errors, float learningRate)
    {
        var weights = _weights;
        var input = _lastInput;
        var output = _lastOutput;
        var bias = _bias;
        var activation = _activation;
        var buffer = _backwardBuffer;

        int simd = Vector<float>.Count;

        for (int i = 0; i < buffer.Length; i++)
            buffer[i] = 0f;

        int offset = _weightOffset;

        for (int n = 0; n < _neurons; n++)
        {
            float derivative = activation.Derivative(output[n]);
            float delta = errors[n] * derivative;

            var deltaVec = new Vector<float>(delta);

            int i = 0;

            for (; i <= _inputs - simd; i += simd)
            {
                int index = offset + i;

                var w = new Vector<float>(weights, index);
                var inp = new Vector<float>(input, i);

                var err = new Vector<float>(buffer, i);
                err += w * deltaVec;
                err.CopyTo(buffer, i);

                var grad = deltaVec * inp;

                w += grad * learningRate;

                w.CopyTo(weights, index);
            }

            for (; i < _inputs; i++)
            {
                int index = offset + i;

                float weight = weights[index];

                buffer[i] += delta * weight;

                weights[index] += learningRate * (delta * input[i]);
            }

            bias[_biasOffset + n] += learningRate * delta;

            offset += _inputs;
        }

        return buffer;
    }
}