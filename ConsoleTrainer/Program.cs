using EasyNeuralNetwork;
using System.Diagnostics;

var model = CreateModel();
WriteModelInfo(model);
Train(model);
Forward(model);
PlotLoss(model);

static NeuralNetworkModel CreateModel()
{
    var modelbuilder = new NeuralNetworkModelBuilder();

    var sw = Stopwatch.StartNew();
    var model = modelbuilder
     .SetInputSize(2)
     .AddLayer(x => x
         .SetNeuronsCount(4)
         .SetActivationFunction(ActivationFunctionType.Tanh))
     .AddLayer(x => x
         .SetNeuronsCount(1)
         .SetActivationFunction(ActivationFunctionType.Sigmoid))
     .Build();

    sw.Stop();

    Console.WriteLine("Время билда: " + sw.Elapsed);
    Console.WriteLine();

    return model;
}


static void WriteModelInfo(NeuralNetworkModel model)
{
    Console.WriteLine("-----Характеристика------");
    Console.WriteLine("Шагов: " + model.TrainSteps);
    Console.WriteLine("Количество слоев: " + model.LayerCount);
    Console.WriteLine("Количество нейронов: " + model.NeuronsCount);
    Console.WriteLine("Количество связей: " + model.NeuronsConnections);
    Console.WriteLine();
}


static void Train(NeuralNetworkModel model)
{
    Console.WriteLine("-----Начало обучения------");

    var sw = Stopwatch.StartNew();

    Sample[] data =
    [
       new([1f,1f],[0f]),
       new([1f,0f],[1f]),
       new([0f,1f],[1f]),
       new([0f,0f],[0f]),
    ];

    var epoch = 3000;

    for (int i = 0; i < epoch; i++)
    {
        Random.Shared.Shuffle(data);

        for (int j = 0; j < data.Length; j++)
        {
            model.Train(data[j].input, data[j].target, 0.1f, true, historyStepCount: epoch / 10);
        }
    }

    sw.Stop();
    Console.WriteLine("Время обучения: " + sw.Elapsed);
    Console.WriteLine("Шагов: " + model.TrainSteps);
    Console.WriteLine();
}

static void Forward(NeuralNetworkModel model)
{
    Console.WriteLine("-----Тест на тех же данных------");
    Console.WriteLine("Шагов: " + model.TrainSteps);
    Console.WriteLine();

    float[][] inputs = [[0, 0], [0, 1], [1, 0], [1, 1]];

    for (int j = 0; j < inputs.Length; j++)
    {
        Console.WriteLine(string.Join(",",model.Forward(inputs[j])));
    }

    Console.WriteLine();
    Console.WriteLine("Тест закончен");
    Console.WriteLine();
}

static float[] RandomInput()
{
    var input = new float[10];

    for (int i = 0; i < input.Length; i++)
        input[i] = Random.Shared.NextSingle();

    return input;
}

void PlotLoss(NeuralNetworkModel model)
{
    var loss = model.LossHistory.ToArray();

    var epochs = Enumerable.Range(0, loss.Length).ToArray();

    var plt = new ScottPlot.Plot();

    plt.Add.Scatter(epochs.Select(x => (double)x).ToArray(),
                   loss.Select(x => (double)x).ToArray());

    plt.SavePng("loss.png", 600, 400);
}

record struct Sample(float[] input, float[] target);