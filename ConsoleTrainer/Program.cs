using EasyNeuralNetwork;
using EasyNeuralNetwork.Activations;
using System.Diagnostics;
using Newtonsoft.Json;

var model = CreateModel();
WriteModelInfo(model);
Train(model);
Forward(model);
PlotLoss(model);
Export(model);

static NeuralNetworkModel CreateModel()
{
    var modelbuilder = new NeuralNetworkModelBuilder()
        .SetInputSize(2);

    var sw = Stopwatch.StartNew();

    for (int i = 0; i < 1; i++)
    {
        modelbuilder.AddLayer(x => x
         .SetNeuronsCount(8)
         .SetActivationFunction(new ReluActivation()));
    }

    modelbuilder.AddLayer(x => x
         .SetNeuronsCount(1)
         .SetActivationFunction(new SigmoidActivation()));

    var model = modelbuilder.Build();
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
       new([0f, 0f],[0f]),
       new([1f, 0f],[1f]),
       new([0f, 1f],[1f]),
       new([1f, 1f],[0f]),
    ];

    var epoch = 200;

    for (int i = 0; i < epoch; i++)
    {
        Random.Shared.Shuffle(data);

        for (int j = 0; j < data.Length; j++)
        {
            model.Train(data[j].input, data[j].target, 0.1f, true, historyStepCount: 1);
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

    float[][] inputs = [[0f, 0f], [0f, 1f], [1f, 0f], [1f, 1f]];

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

void Export(NeuralNetworkModel model)
{
    var settings = new JsonSerializerSettings
    {
        Formatting = Formatting.Indented,
        ContractResolver = new Newtonsoft.Json.Serialization.DefaultContractResolver
        {
            DefaultMembersSearchFlags = System.Reflection.BindingFlags.Public |
                                            System.Reflection.BindingFlags.NonPublic |
                                            System.Reflection.BindingFlags.Instance
        }
    };

    string json = JsonConvert.SerializeObject(model, settings);
    File.WriteAllText("model.json", json);

    Console.WriteLine("JSON создан с private полями через Newtonsoft.Json!");
}

record struct Sample(float[] input, float[] target);