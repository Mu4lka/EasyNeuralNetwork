using EasyNeuralNetwork;
using System.Diagnostics;

var builder = WebApplication.CreateBuilder(args);
var modelbuilder = new NeuralNetworkModelBuilder()
    .SetNumberOfInputsToNeuronsInInputLayer(10)
    .SetNumberOfNeuronsInInputLayer(2048)
    .SetNumberOfNeuronsInOutputLayer(10);

for (int i = 1; i < 2048; i += 16)
{
    modelbuilder.AddInnerLayer(2048 - i);
}

var sw = Stopwatch.StartNew();
var model = modelbuilder.Build();
sw.Stop();

Console.WriteLine(sw.Elapsed);
Console.WriteLine(model.LayerCount);
Console.WriteLine(model.NeuronsCount);
Console.WriteLine(model.NeuronsConnections);
Console.WriteLine();

var input = new float[10];

for (int i = 0; i < input.Length; i++)
    input[i] = Random.Shared.NextSingle();

sw = Stopwatch.StartNew();
for (int i = 0; i < 100; i++)
{
    var result = model.Forward(input);
    Console.WriteLine(string.Join(", ", result));
}
sw.Stop();
Console.WriteLine(sw.Elapsed);
sw.Reset();
var app = builder.Build();

app.MapGet("/", () => "Hello World!");

app.Run();
