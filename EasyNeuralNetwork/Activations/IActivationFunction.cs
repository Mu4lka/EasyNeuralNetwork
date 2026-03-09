namespace EasyNeuralNetwork.Activations;

public interface IActivationFunction
{
    float Activate(float x);
    float Derivative(float y);
}
