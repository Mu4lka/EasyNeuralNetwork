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

        int simd = Vector<float>.Count;

        int offset = _weightOffset;

        for (int n = 0; n < _neurons; n++)
        {
            float sum = _bias[_biasOffset + n];

            int i = 0;

            for (; i <= _inputs - simd; i += simd)
            {
                var vInput = new Vector<float>(input, i);
                var vWeight = new Vector<float>(_weights, offset + i);

                sum += Vector.Dot(vInput, vWeight);
            }

            for (; i < _inputs; i++)
                sum += _weights[offset + i] * input[i];

            output[n] = _activation.Activate(sum);

            offset += _inputs;
        }

        return output;
    }

    public float[] Backward(float[] errors, float learningRate, int step)
    {
        ClearBackwardBuffer();

        float beta1Pow = MathF.Pow(Beta1, step);
        float beta2Pow = MathF.Pow(Beta2, step);

        int offset = _weightOffset;

        for (int n = 0; n < _neurons; n++)
        {
            float delta = ComputeDelta(errors, n);

            UpdateNeuronWeights(delta, offset, learningRate, beta1Pow, beta2Pow);

            UpdateBias(n, delta, learningRate, beta1Pow, beta2Pow);

            offset += _inputs;
        }

        return _backwardBuffer;
    }

    private void ClearBackwardBuffer()
    {
        for (int i = 0; i < _backwardBuffer.Length; i++)
            _backwardBuffer[i] = 0f;
    }

    private float ComputeDelta(float[] errors, int neuronIndex)
    {
        float derivative = _activation.Derivative(_lastOutput[neuronIndex]);
        return errors[neuronIndex] * derivative;
    }

    private void UpdateNeuronWeights(
        float delta,
        int weightOffset,
        float learningRate,
        float beta1Pow,
        float beta2Pow)
    {
        for (int i = 0; i < _inputs; i++)
        {
            int index = weightOffset + i;

            float weight = _weights[index];

            AccumulateBackwardError(i, weight, delta);

            float grad = delta * _lastInput[i];

            float m = UpdateFirstMoment(_mWeights, index, grad);
            float v = UpdateSecondMoment(_vWeights, index, grad);

            float mHat = m / (1 - beta1Pow);
            float vHat = v / (1 - beta2Pow);

            _weights[index] += learningRate * mHat / (MathF.Sqrt(vHat) + Epsilon);
        }
    }

    private void AccumulateBackwardError(int inputIndex, float weight, float delta)
    {
        _backwardBuffer[inputIndex] += delta * weight;
    }

    private void UpdateBias(
        int neuronIndex,
        float delta,
        float learningRate,
        float beta1Pow,
        float beta2Pow)
    {
        int index = _biasOffset + neuronIndex;

        float grad = delta;

        float m = UpdateFirstMoment(_mBias, index, grad);
        float v = UpdateSecondMoment(_vBias, index, grad);

        float mHat = m / (1 - beta1Pow);
        float vHat = v / (1 - beta2Pow);

        _bias[index] += learningRate * mHat / (MathF.Sqrt(vHat) + Epsilon);
    }

    private static float UpdateFirstMoment(float[] buffer, int index, float grad)
    {
        return buffer[index] = Beta1 * buffer[index] + (1 - Beta1) * grad;
    }

    private static float UpdateSecondMoment(float[] buffer, int index, float grad)
    {
        return buffer[index] = Beta2 * buffer[index] + (1 - Beta2) * grad * grad;
    }
}