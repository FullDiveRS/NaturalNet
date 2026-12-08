namespace NaturalNet.NaturalNetwork;

/// <summary>
/// The micro neural network at the heart of the Natural Network: a
/// <c>InputDim → Hidden (tanh) → 1 (sigmoid)</c> MLP trained with plain
/// stochastic-gradient backpropagation on binary cross-entropy to predict
/// whether two adjacent tokens should merge into one phrase token.
/// </summary>
public sealed class MergeNet
{
    private readonly float[,] _w1; // [InputDim, Hidden]
    private readonly float[] _b1;  // [Hidden]
    private readonly float[] _w2;  // [Hidden]
    private float _b2;

    /// <summary>Number of input features.</summary>
    public int InputDim { get; }

    /// <summary>Number of hidden units.</summary>
    public int Hidden { get; }

    /// <summary>Creates a randomly (deterministically) initialized network.</summary>
    public MergeNet(int inputDim, int hidden, int seed = 7)
    {
        if (inputDim < 1) throw new ArgumentOutOfRangeException(nameof(inputDim));
        if (hidden < 1) throw new ArgumentOutOfRangeException(nameof(hidden));
        InputDim = inputDim;
        Hidden = hidden;
        _w1 = new float[inputDim, hidden];
        _b1 = new float[hidden];
        _w2 = new float[hidden];

        var rng = new Random(seed);
        var k1 = Math.Sqrt(6.0 / (inputDim + hidden));
        for (var i = 0; i < inputDim; i++)
            for (var j = 0; j < hidden; j++)
                _w1[i, j] = (float)((rng.NextDouble() * 2.0 - 1.0) * k1);
        var k2 = Math.Sqrt(6.0 / (hidden + 1));
        for (var j = 0; j < hidden; j++)
        {
            _w2[j] = (float)((rng.NextDouble() * 2.0 - 1.0) * k2);
            _b1[j] = 0f;
        }
        _b2 = 0f;
    }

    /// <summary>Forward pass: returns the merge probability of the adjacent pair described by feature vector <paramref name="x"/>.</summary>
    public double Predict(float[] x)
    {
        ValidateInput(x);
        var h = new float[Hidden];
        Forward(x, h);
        return Sigmoid(HiddenDot(h));
    }

    /// <summary>
    /// Runs one SGD epoch over <paramref name="dataset"/> (shuffled with the given seed).
    /// Returns the mean binary cross-entropy loss of the epoch.
    /// </summary>
    public double TrainEpoch(IReadOnlyList<TrainingExample> dataset, double learningRate, int seed)
    {
        ArgumentNullException.ThrowIfNull(dataset);
        // Fisher-Yates over an index array so the caller's dataset is untouched.
        var order = new int[dataset.Count];
        for (var i = 0; i < order.Length; i++) order[i] = i;
        var rng = new Random(seed);
        for (var i = order.Length - 1; i > 0; i--)
        {
            var j = rng.Next(i + 1);
            (order[i], order[j]) = (order[j], order[i]);
        }

        double lossSum = 0;
        foreach (var idx in order)
        {
            var ex = dataset[idx];
            ValidateInput(ex.X);
            var h = new float[Hidden];
            Forward(ex.X, h);
            var z = HiddenDot(h);
            var p = Sigmoid(z);
            var y = ex.Label;

            var eps = 1e-7;
            lossSum += -(y * Math.Log(p + eps) + (1 - y) * Math.Log(1 - p + eps));

            // Backprop (dL/dz = p - y for BCE + sigmoid).
            var dz = p - y;
            for (var j = 0; j < Hidden; j++)
            {
                var dh = dz * _w2[j];                    // dL/dh[j]
                var dhPre = dh * (1f - h[j] * h[j]);     // through tanh
                _w2[j] -= (float)(learningRate * dz * h[j]);
                _b2 -= (float)(learningRate * dz);
                _b1[j] -= (float)(learningRate * dhPre);
                for (var i = 0; i < InputDim; i++)
                    _w1[i, j] -= (float)(learningRate * ex.X[i] * dhPre);
            }
        }
        return lossSum / dataset.Count;
    }

    private void Forward(float[] x, float[] h)
    {
        for (var j = 0; j < Hidden; j++)
        {
            var s = _b1[j];
            for (var i = 0; i < InputDim; i++) s += x[i] * _w1[i, j];
            h[j] = MathF.Tanh(s);
        }
    }

    private float HiddenDot(float[] h)
    {
        var z = _b2;
        for (var j = 0; j < Hidden; j++) z += _w2[j] * h[j];
        return z;
    }

    private void ValidateInput(float[] x)
    {
        if (x.Length != InputDim)
            throw new ArgumentException($"Feature vector length {x.Length} != InputDim {InputDim}.");
        foreach (var v in x)
            if (!float.IsFinite(v)) throw new ArgumentException("Feature vector contains NaN/Infinity.");
    }

    /// <summary>Overwrites all parameters (used when loading a saved model).</summary>
    public void SetWeights(float[,] w1, float[] b1, float[] w2, float b2)
    {
        if (w1.GetLength(0) != InputDim || w1.GetLength(1) != Hidden)
            throw new ArgumentException("w1 shape mismatch.");
        if (b1.Length != Hidden || w2.Length != Hidden) throw new ArgumentException("bias shape mismatch.");
        Array.Copy(w1, _w1, w1.Length);
        Array.Copy(b1, _b1, b1.Length);
        Array.Copy(w2, _w2, w2.Length);
        _b2 = b2;
    }

    /// <summary>Row-major flattened view of the first-layer weights (for export).</summary>
    public float[] ExportW1()
    {
        var flat = new float[InputDim * Hidden];
        var k = 0;
        for (var i = 0; i < InputDim; i++)
            for (var j = 0; j < Hidden; j++)
                flat[k++] = _w1[i, j];
        return flat;
    }

    /// <summary>Flattened views of all parameters (for export).</summary>
    public (float[] W1, float[] B1, float[] W2, float B2) ExportWeights() =>
        (ExportW1(), (float[])_b1.Clone(), (float[])_w2.Clone(), _b2);

    internal static double Sigmoid(double z) => 1.0 / (1.0 + Math.Exp(-z));
}

/// <summary>A single supervised pair: feature vector and merge label (1 = merge, 0 = keep apart).</summary>
public sealed record TrainingExample(float[] X, double Label);
